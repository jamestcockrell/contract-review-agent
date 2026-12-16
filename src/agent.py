"""Contract review agent: Claude decides which tools to call and writes a memo.

Tools available to Claude:
    extract_clauses       - pull the 10 key clauses with risk ratings (src/extractor.py)
    compare_to_playbook   - set clauses against the firm playbook (data/playbook.json)
    find_missing_clauses  - list absent clauses and standard protections
    draft_memo            - save a one-page review memo to results/<contract>_memo.md

Usage:
    python -m src.agent data/contracts/05_supply__MEDIWOUNDLTD.txt --represent MediWound
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import anthropic
from anthropic import beta_tool
from anthropic.lib.tools import ToolError

from src import config
from src.extractor import CLAUSES, RESULTS_DIR, extract_clauses, save_result

PLAYBOOK_PATH = Path(__file__).resolve().parent.parent / "data" / "playbook.json"

# A one-page memo is about 500-650 words.
MEMO_WORD_LIMIT = 650

SYSTEM_PROMPT = """\
You are a senior commercial contracts attorney at a law firm. You review an \
agreement for one client (the represented party) and deliver a one-page review \
memo to that client.

You have four tools. Decide which to call and in what order; call a tool again \
only if you need to. extract_clauses must run before the tools that work from \
its results. Finish by calling draft_memo exactly once with the final memo; a \
review is not complete until draft_memo has succeeded.

Writing the memo:
- Write for a business reader, from the represented party's point of view.
- Ground every point in the tool results: the extracted clauses, the firm \
playbook and the missing-clause check. Never invent contract terms, and say so \
when a term is redacted rather than guessing it.
- Red flags: the issues that most threaten the client, most serious first, each \
naming the clause and the concrete risk.
- Missing protections: what the contract lacks that the playbook expects.
- Negotiation points: specific asks, in priority order, each tied to a red flag \
or missing protection, with the playbook's fallback position where useful.
- Be concise: the whole memo must fit on one page (under {limit} words). Prefer \
3-6 items per list.

After draft_memo succeeds, reply with one sentence confirming the memo was saved.
""".format(limit=MEMO_WORD_LIMIT)


# --------------------------------------------------------------------------- #
# Run state shared by the tools, and cost accounting.
# --------------------------------------------------------------------------- #
@dataclass
class UsageRecord:
    source: str  # "agent turn 1", "extract_clauses tool", ...
    model: str
    input_tokens: int
    output_tokens: int
    cache_write_tokens: int = 0
    cache_read_tokens: int = 0

    @property
    def cost(self) -> float | None:
        price = config.PRICES.get(self.model)
        if price is None:
            return None
        return (
            self.input_tokens * price["input"]
            + self.output_tokens * price["output"]
            + self.cache_write_tokens * price["cache_write"]
            + self.cache_read_tokens * price["cache_read"]
        ) / 1_000_000


@dataclass
class ReviewSession:
    contract_path: Path
    contract_text: str
    represent: str | None
    out_dir: Path = RESULTS_DIR
    extraction: dict | None = None
    memo_path: Path | None = None
    tool_calls: list[str] = field(default_factory=list)
    usage: list[UsageRecord] = field(default_factory=list)

    @property
    def total_cost(self) -> float | None:
        costs = [u.cost for u in self.usage]
        return None if any(c is None for c in costs) else sum(costs)

    def require_extraction(self) -> dict:
        if self.extraction is None:
            raise ToolError("No clauses extracted yet. Call extract_clauses first.")
        return self.extraction


def load_playbook(path: Path = PLAYBOOK_PATH) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- #
# Tools. Built per session so each tool can read and update the run state.
# --------------------------------------------------------------------------- #
def build_tools(session: ReviewSession, client: anthropic.Anthropic, playbook: dict) -> list:

    @beta_tool(name="extract_clauses")
    def extract_clauses_tool() -> str:
        """Extract the 10 key clauses (parties, term, renewal, termination,
        liability_cap, indemnification, governing_law, non_compete, assignment,
        confidentiality) from the contract under review. For each clause it
        returns an exact quote, a plain-English summary, a low/medium/high risk
        rating from the represented party's point of view, and whether key terms
        are redacted; absent clauses are null. Takes no input. Call this first."""
        session.tool_calls.append("extract_clauses")
        result = extract_clauses(session.contract_text, client=client, represent=session.represent)
        result["source_file"] = str(session.contract_path)
        session.extraction = result
        save_result(result, session.contract_path, session.out_dir)
        session.usage.append(UsageRecord(
            source="extract_clauses tool",
            model=result["model"],
            input_tokens=result["usage"]["input_tokens"],
            output_tokens=result["usage"]["output_tokens"],
        ))
        shown = {k: v for k, v in result.items() if k not in ("usage", "model", "source_file")}
        return json.dumps(shown, ensure_ascii=False)

    @beta_tool
    def compare_to_playbook(clauses: list[str] | None = None) -> str:
        """Compare extracted clauses against the firm playbook of preferred
        positions. For each clause, returns the playbook's importance, preferred
        position, acceptable fallback, red flags and negotiation tip next to the
        extracted summary, quote and risk rating, plus signals worth checking
        (high risk, redacted terms, missing critical clause, unverified quote).
        Use it to judge whether each clause meets the preferred position, only
        the fallback, or falls short. Requires extract_clauses first.

        Args:
            clauses: Clause names to compare. Omit to compare all 10.
        """
        session.tool_calls.append("compare_to_playbook")
        extraction = session.require_extraction()
        names = clauses or CLAUSES
        unknown = [n for n in names if n not in CLAUSES]
        if unknown:
            raise ToolError(f"Unknown clause names {unknown}. Valid names: {CLAUSES}")

        comparison = {}
        for name in names:
            rules = playbook["clauses"][name]
            clause = extraction[name]
            signals = []
            if clause is None:
                signals.append(f"clause absent ({rules['importance']} in playbook)")
            else:
                if clause["risk"] == "high":
                    signals.append("rated high risk")
                if clause["redacted"]:
                    signals.append("key terms redacted")
                if not clause.get("quote_verified", True):
                    signals.append("quote not found verbatim in contract - check before relying on it")
            comparison[name] = {
                "playbook": rules,
                "contract": None if clause is None else {
                    "quote": clause["quote"],
                    "summary": clause["summary"],
                    "risk": clause["risk"],
                    "risk_reason": clause["risk_reason"],
                },
                "signals": signals,
            }
        return json.dumps({
            "represented_party": extraction["represented_party"],
            "comparison": comparison,
        }, ensure_ascii=False)

    @beta_tool
    def find_missing_clauses() -> str:
        """Find what the contract lacks. Lists which of the 10 key clauses are
        absent, with their playbook importance, and checks the full contract
        text for the playbook's standard protections (force majeure, warranties,
        insurance, audit rights, notices, entire agreement, survival, supply
        security). A protection marked absent had none of its keywords in the
        text; one marked present may still be weak. Requires extract_clauses
        first."""
        session.tool_calls.append("find_missing_clauses")
        extraction = session.require_extraction()
        missing = [
            {
                "clause": name,
                "importance": playbook["clauses"][name]["importance"],
                "playbook_position": playbook["clauses"][name]["preferred_position"],
            }
            for name in CLAUSES if extraction[name] is None
        ]
        text = session.contract_text.lower()
        protections = []
        for item in playbook["standard_protections"]:
            hits = [k for k in item["keywords"] if k.lower() in text]
            protections.append({
                "protection": item["name"],
                "status": "present" if hits else "absent",
                "matched_keywords": hits,
                "why_it_matters": item["why_it_matters"],
            })
        return json.dumps({
            "missing_key_clauses": missing,
            "standard_protections": protections,
        }, ensure_ascii=False)

    @beta_tool
    def draft_memo(
        headline: str,
        summary: str,
        red_flags: list[str],
        missing_protections: list[str],
        negotiation_points: list[str],
    ) -> str:
        """Save the final one-page review memo as Markdown. Each list item is one
        self-contained point; start it with the clause or topic in bold, e.g.
        "**Termination:** ...". Do not add numbering or bullets yourself. The
        whole memo must stay under the word limit; if it is too long the tool
        returns an error and you should call it again with a tighter version.

        Args:
            headline: One-line bottom line for the client, e.g. "Sign after fixing two points".
            summary: 2-4 sentences on what the contract is and the overall risk to the client.
            red_flags: The most serious risks to the client, most serious first.
            missing_protections: Protections the contract lacks that the playbook expects.
            negotiation_points: Specific asks in priority order.
        """
        session.tool_calls.append("draft_memo")
        extraction = session.require_extraction()
        empty = [n for n, v in [("headline", headline), ("summary", summary),
                                ("red_flags", red_flags), ("negotiation_points", negotiation_points)]
                 if not v]
        if empty:
            raise ToolError(f"These fields are empty: {empty}. Fill them in and call draft_memo again.")

        memo = render_memo(
            contract_name=session.contract_path.name,
            contract_type=extraction["contract_type"],
            represented_party=extraction["represented_party"],
            headline=headline,
            summary=summary,
            red_flags=red_flags,
            missing_protections=missing_protections,
            negotiation_points=negotiation_points,
        )
        words = len(re.findall(r"\w+", memo))
        if words > MEMO_WORD_LIMIT:
            raise ToolError(
                f"The memo is {words} words; the one-page limit is {MEMO_WORD_LIMIT}. "
                "Shorten it and call draft_memo again."
            )

        session.out_dir.mkdir(parents=True, exist_ok=True)
        path = session.out_dir / f"{session.contract_path.stem}_memo.md"
        path.write_text(memo, encoding="utf-8")
        session.memo_path = path
        return f"Memo saved to {path} ({words} words)."

    return [extract_clauses_tool, compare_to_playbook, find_missing_clauses, draft_memo]


def render_memo(
    *,
    contract_name: str,
    contract_type: str,
    represented_party: str,
    headline: str,
    summary: str,
    red_flags: list[str],
    missing_protections: list[str],
    negotiation_points: list[str],
) -> str:
    today = date.today()

    def bullets(items: list[str]) -> str:
        return "\n".join(f"- {item.strip()}" for item in items) if items else "- None identified."

    def numbered(items: list[str]) -> str:
        return "\n".join(f"{i}. {item.strip()}" for i, item in enumerate(items, 1))

    return f"""# Contract Review Memo

- **Contract:** {contract_type} (`{contract_name}`)
- **Prepared for:** {represented_party}
- **Date:** {today:%B} {today.day}, {today.year}

**Bottom line:** {headline.strip()}

## Summary

{summary.strip()}

## Red flags

{bullets(red_flags)}

## Missing protections

{bullets(missing_protections)}

## Suggested negotiation points

{numbered(negotiation_points)}

---
*Prepared with AI assistance from the firm playbook. Quotes and summaries should be checked against the signed contract before relying on them.*
"""


# --------------------------------------------------------------------------- #
# The agent loop.
# --------------------------------------------------------------------------- #
class AgentError(RuntimeError):
    """Raised when the agent finishes without producing a memo."""


def review_contract(
    contract_path: str | Path,
    *,
    represent: str | None = None,
    out_dir: Path = RESULTS_DIR,
    client: anthropic.Anthropic | None = None,
    verbose: bool = True,
) -> ReviewSession:
    """Run the review agent on a .txt contract and return the finished session."""
    contract_path = Path(contract_path)
    text = contract_path.read_text(encoding="utf-8", errors="replace")
    if not text.strip():
        raise ValueError("Contract text is empty.")

    client = client or anthropic.Anthropic()
    session = ReviewSession(contract_path, text, represent, out_dir)
    tools = build_tools(session, client, load_playbook())

    party = represent or "the first party named in the contract"
    request = (
        f"Review the contract `{contract_path.name}` on behalf of {party} and "
        "deliver the one-page review memo."
    )

    runner = client.beta.messages.tool_runner(
        model=config.MODEL,
        max_tokens=config.AGENT_MAX_TOKENS,
        max_iterations=config.AGENT_MAX_TURNS,
        system=SYSTEM_PROMPT,
        tools=tools,
        messages=[{"role": "user", "content": request}],
        output_config={"effort": config.AGENT_EFFORT},
        # Cache the growing conversation so each turn re-reads it cheaply.
        cache_control={"type": "ephemeral"},
        # Re-run on another model if this one declines for safety reasons.
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
    )

    message = None
    for turn, message in enumerate(runner, 1):
        u = message.usage
        session.usage.append(UsageRecord(
            source=f"agent turn {turn}",
            model=message.model,
            input_tokens=u.input_tokens,
            output_tokens=u.output_tokens,
            cache_write_tokens=u.cache_creation_input_tokens or 0,
            cache_read_tokens=u.cache_read_input_tokens or 0,
        ))
        if verbose:
            calls = [b.name for b in message.content if b.type == "tool_use"]
            print(f"turn {turn}: {', '.join(calls) if calls else 'done'}", flush=True)
        if message.stop_reason in ("refusal", "max_tokens"):
            runner.close()
            break

    if message is not None and message.stop_reason == "refusal":
        category = message.stop_details.category if message.stop_details else None
        raise AgentError(f"Claude declined to review this contract (category: {category}).")
    if message is not None and message.stop_reason == "max_tokens":
        raise AgentError(
            f"A turn hit the {config.AGENT_MAX_TOKENS}-token limit; raise AGENT_MAX_TOKENS in src/config.py."
        )
    if session.memo_path is None:
        raise AgentError(
            f"The agent stopped after {len(session.usage)} turns without saving a memo "
            f"(tools called: {session.tool_calls})."
        )
    return session


def print_cost(session: ReviewSession) -> None:
    print("\nCost breakdown")
    for u in session.usage:
        cost = "n/a" if u.cost is None else f"${u.cost:.4f}"
        cache = f", cache write {u.cache_write_tokens:,} / read {u.cache_read_tokens:,}" \
            if (u.cache_write_tokens or u.cache_read_tokens) else ""
        print(f"  {u.source:<22} {u.model:<18} in {u.input_tokens:>6,}  out {u.output_tokens:>6,}{cache}  {cost}")
    total = session.total_cost
    print(f"  Total: {'n/a (unpriced model)' if total is None else f'${total:.4f}'}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Review a contract and write a one-page memo.")
    parser.add_argument("contract", help="Path to a .txt contract")
    parser.add_argument("--represent", metavar="PARTY",
                        help="Party the review is for (default: the first party named in the contract)")
    parser.add_argument("--out-dir", type=Path, default=RESULTS_DIR,
                        help="Folder for the memo and extraction JSON (default: results/)")
    args = parser.parse_args()

    try:
        session = review_contract(args.contract, represent=args.represent, out_dir=args.out_dir)
    except (AgentError, anthropic.APIError) as e:
        raise SystemExit(f"Error: {e}")

    print(f"\nTools called: {' -> '.join(session.tool_calls)}")
    print(f"Memo saved to {session.memo_path}")
    print_cost(session)


if __name__ == "__main__":
    main()
