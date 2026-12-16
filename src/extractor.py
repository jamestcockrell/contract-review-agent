"""Extract key clauses from a contract with Claude and return structured JSON.

Usage:
    from src.extractor import extract_clauses
    result = extract_clauses(contract_text)

    # or from the command line:
    python -m src.extractor data/contracts/05_supply__MEDIWOUNDLTD.txt
    python -m src.extractor data/contracts/05_supply__MEDIWOUNDLTD.txt --represent MediWound

Risk is always rated from one party's point of view. Pass `represent` to name
that party; by default it is the first party named in the contract.
The command line saves results as JSON in results/.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Literal, Optional

import anthropic
from pydantic import BaseModel, Field

from src import config

# Where the command line saves extraction results.
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"

# The 10 clauses we extract, in output order.
CLAUSES = [
    "parties",
    "term",
    "renewal",
    "termination",
    "liability_cap",
    "indemnification",
    "governing_law",
    "non_compete",
    "assignment",
    "confidentiality",
]

# Redaction markers used in SEC-filed contracts, e.g. [***], [*], [ * * * ],
# [Confidential Treatment Requested].
REDACTION_PATTERN = re.compile(
    r"\[\s*(?:\*\s*)+\]|\[\s*confidential treatment requested\s*\]", re.IGNORECASE
)


# --------------------------------------------------------------------------- #
# Output schema. Claude's response is constrained to match it exactly.
# --------------------------------------------------------------------------- #
class Clause(BaseModel):
    quote: str = Field(
        description="Exact text copied verbatim from the contract. If the clause "
        "spans separate passages, join them with ' ... '. Keep redaction "
        "markers such as [***] exactly as they appear."
    )
    summary: str = Field(
        description="One to three plain-English sentences a non-lawyer can understand."
    )
    risk: Literal["low", "medium", "high"]
    risk_reason: str = Field(
        description="Why this risk rating, from the perspective of the "
        "represented party only. Mention one-sidedness, unusual terms, or "
        "uncertainty caused by redactions."
    )
    redacted: bool = Field(
        description="True if key terms of this clause (amounts, dates, "
        "durations, names) are hidden by redaction markers."
    )


class ContractExtraction(BaseModel):
    contract_type: str = Field(description="E.g. 'Supply Agreement', 'Franchise Agreement'.")
    represented_party: str = Field(
        description="The party whose perspective every risk rating takes, "
        "by its name as it appears in the contract."
    )
    parties: Optional[Clause]
    term: Optional[Clause]
    renewal: Optional[Clause]
    termination: Optional[Clause]
    liability_cap: Optional[Clause]
    indemnification: Optional[Clause]
    governing_law: Optional[Clause]
    non_compete: Optional[Clause]
    assignment: Optional[Clause]
    confidentiality: Optional[Clause]


SYSTEM_PROMPT = """\
You are an experienced commercial contracts attorney reviewing an agreement \
on behalf of one party to it (the represented party, named in the request). \
Extract the clauses requested and assess their risk to that party.

Clauses to extract:
- parties: who is bound by the agreement and their roles.
- term: how long the agreement lasts and when it starts.
- renewal: automatic or optional renewal or extension.
- termination: who can end the agreement, how, and with what notice or penalty.
- liability_cap: limits on or exclusions of damages or liability.
- indemnification: who must defend or compensate whom, and for what.
- governing_law: which jurisdiction's law applies, plus venue or arbitration.
- non_compete: non-compete, exclusivity, or non-solicitation restrictions.
- assignment: whether the contract can be transferred, including on change of control.
- confidentiality: obligations to protect confidential information.

Rules:
1. Quote exactly. `quote` must be copied character-for-character from the \
contract. Never paraphrase, fix typos, or fill gaps inside a quote. If the \
clause is spread across sections, quote the most important passages and join \
them with " ... ".
2. Missing clauses are null. If the contract has no provision for a clause, \
return null for it. Do not infer a clause from general legal default rules.
3. Redactions. Text such as [***], [*] or [ * * * ] marks confidential terms \
the filer removed. Keep the markers in quotes exactly as written, set \
`redacted` to true when the clause's key terms are hidden, and never guess \
the hidden value. Say in the summary what is unknown (e.g. "the fee is \
redacted") and let the uncertainty inform the risk rating.
4. Risk ratings:
   - low: standard, balanced, market terms.
   - medium: somewhat one-sided, vague, or missing protections worth negotiating.
   - high: strongly one-sided, uncapped exposure, very broad restrictions, or \
key terms that cannot be assessed.
   Ground every risk_reason in the quoted language.
5. Perspective. Rate every clause only from the represented party's point of \
view. A term that is one-sided in the represented party's favor is low risk \
for it, even if it is harsh on the other side; a term that is one-sided \
against it is medium or high. Never switch perspective between clauses. Set \
`represented_party` to that party's name as the contract gives it.
"""


def _perspective_instruction(represent: str | None) -> str:
    if represent:
        return (f"You represent: {represent}. If no party matches that name, "
                "represent the party it most plausibly refers to.")
    return ("You represent the first party named in the contract's opening "
            "paragraph or preamble.")


class ExtractionError(RuntimeError):
    """Raised when Claude can't produce a usable extraction."""


def _normalize(text: str) -> str:
    """Collapse whitespace and unify quote characters for fuzzy matching."""
    text = text.replace("“", '"').replace("”", '"')
    text = text.replace("‘", "'").replace("’", "'")
    return re.sub(r"\s+", " ", text).strip().lower()


def _line_key(line: str) -> str:
    """A line with any trailing page number removed, for spotting repeats."""
    return re.sub(r"\s*(?:page\s*)?\d+\s*$", "", line.strip(), flags=re.IGNORECASE)


def _strip_repeated_lines(text: str, min_repeats: int = 3, min_length: int = 20) -> str:
    """Remove lines that repeat across pages, such as SEC filing headers and
    footers ("*** Confidential treatment has been requested...", "Source: ...").

    These often fall mid-sentence at page breaks, so a quote that runs across
    a page legitimately skips them.
    """
    lines = text.splitlines()
    counts = Counter(k for k in map(_line_key, lines) if len(k) >= min_length)
    repeated = {k for k, n in counts.items() if n >= min_repeats}
    return "\n".join(line for line in lines if _line_key(line) not in repeated)


def _quote_found(quote: str, contract_text: str) -> bool:
    """Check that every ' ... '-separated piece of a quote appears in the contract.

    A piece may match the text as written or the text with repeated page
    headers and footers removed. Matching either keeps quotes that include a
    repeated line (e.g. a signature block) verifiable.
    """
    haystacks = {_normalize(contract_text), _normalize(_strip_repeated_lines(contract_text))}
    pieces = [p for p in re.split(r"\s*(?:\.\.\.|…)\s*", quote) if p.strip()]
    return bool(pieces) and all(
        any(_normalize(p) in h for h in haystacks) for p in pieces
    )


def extract_clauses(
    contract_text: str,
    client: anthropic.Anthropic | None = None,
    *,
    represent: str | None = None,
) -> dict:
    """Send a contract to Claude and return the extracted clauses as a dict.

    Risk is rated from the perspective of `represent` (a party name), or of
    the first party named in the contract when it is None.

    Each clause key maps to either None (clause not present) or:
        {quote, summary, risk, risk_reason, redacted, quote_verified}
    """
    if not contract_text.strip():
        raise ValueError("Contract text is empty.")

    client = client or anthropic.Anthropic()

    # Stream so long contracts and long responses don't hit HTTP timeouts.
    # The fallbacks setting re-runs the request on another model if this one
    # declines it for safety reasons.
    with client.beta.messages.stream(
        model=config.MODEL,
        max_tokens=config.MAX_TOKENS,
        system=SYSTEM_PROMPT,
        messages=[{
            "role": "user",
            "content": f"<contract>\n{contract_text}\n</contract>\n\n"
                       f"{_perspective_instruction(represent)}\n"
                       "Extract the clauses from this contract.",
        }],
        output_format=ContractExtraction,
        output_config={"effort": config.EFFORT},
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
    ) as stream:
        message = stream.get_final_message()

    if message.stop_reason == "refusal":
        category = message.stop_details.category if message.stop_details else None
        raise ExtractionError(f"Claude declined to review this contract (category: {category}).")
    if message.stop_reason == "max_tokens":
        raise ExtractionError(
            f"Response hit the {config.MAX_TOKENS}-token limit before finishing; "
            "raise MAX_TOKENS in src/config.py."
        )
    if message.parsed_output is None:
        raise ExtractionError(f"No structured output returned (stop_reason={message.stop_reason}).")

    result = message.parsed_output.model_dump()

    # Double-check that quotes really appear in the contract, so a paraphrased
    # or invented quote is flagged rather than trusted.
    for name in CLAUSES:
        clause = result[name]
        if clause is not None:
            clause["quote_verified"] = _quote_found(clause["quote"], contract_text)

    result["represent_requested"] = represent
    # Count redactions in the body only: SEC filings often repeat a notice such
    # as "Omissions are designated as [***]" in every page header.
    result["redaction_markers"] = len(
        REDACTION_PATTERN.findall(_strip_repeated_lines(contract_text))
    )
    result["model"] = message.model
    result["usage"] = {
        "input_tokens": message.usage.input_tokens,
        "output_tokens": message.usage.output_tokens,
    }
    return result


def extract_from_file(
    path: str | Path,
    client: anthropic.Anthropic | None = None,
    *,
    represent: str | None = None,
) -> dict:
    """Read a .txt contract from disk and extract its clauses."""
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    result = extract_clauses(text, client=client, represent=represent)
    result["source_file"] = str(path)
    return result


def save_result(result: dict, contract_path: str | Path, out_dir: Path = RESULTS_DIR) -> Path:
    """Write a result to <out_dir>/<contract name>.json and return the path."""
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{Path(contract_path).stem}.json"
    out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract key clauses from a contract.")
    parser.add_argument("contract", help="Path to a .txt contract")
    parser.add_argument("--represent", metavar="PARTY",
                        help="Party whose perspective risk is rated from "
                             "(default: the first party named in the contract)")
    parser.add_argument("--out-dir", type=Path, default=RESULTS_DIR,
                        help="Folder for the JSON result (default: results/)")
    args = parser.parse_args()

    try:
        result = extract_from_file(args.contract, represent=args.represent)
    except (ExtractionError, anthropic.APIError) as e:
        raise SystemExit(f"Error: {e}")

    out_path = save_result(result, args.contract, args.out_dir)
    usage = result["usage"]
    print(f"Represented party: {result['represented_party']}")
    print(f"Tokens: {usage['input_tokens']} in / {usage['output_tokens']} out")
    print(f"Saved to {out_path}")


if __name__ == "__main__":
    main()
