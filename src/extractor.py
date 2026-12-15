"""Extract key clauses from a contract with Claude and return structured JSON.

Usage:
    from src.extractor import extract_clauses
    result = extract_clauses(contract_text)

    # or from the command line:
    python -m src.extractor data/contracts/05_supply__MEDIWOUNDLTD.txt
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Literal, Optional

import anthropic
from pydantic import BaseModel, Field

from src import config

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
        description="Why this risk rating, from the perspective of a party "
        "signing the contract. Mention one-sidedness, unusual terms, or "
        "uncertainty caused by redactions."
    )
    redacted: bool = Field(
        description="True if key terms of this clause (amounts, dates, "
        "durations, names) are hidden by redaction markers."
    )


class ContractExtraction(BaseModel):
    contract_type: str = Field(description="E.g. 'Supply Agreement', 'Franchise Agreement'.")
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
for a client who is about to sign it. Extract the clauses requested and assess \
their risk.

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
"""


class ExtractionError(RuntimeError):
    """Raised when Claude can't produce a usable extraction."""


def _normalize(text: str) -> str:
    """Collapse whitespace and unify quote characters for fuzzy matching."""
    text = text.replace("“", '"').replace("”", '"')
    text = text.replace("‘", "'").replace("’", "'")
    return re.sub(r"\s+", " ", text).strip().lower()


def _quote_found(quote: str, contract_text: str) -> bool:
    """Check that every ' ... '-separated piece of a quote appears in the contract."""
    haystack = _normalize(contract_text)
    pieces = [p for p in re.split(r"\s*(?:\.\.\.|…)\s*", quote) if p.strip()]
    return bool(pieces) and all(_normalize(p) in haystack for p in pieces)


def extract_clauses(contract_text: str, client: anthropic.Anthropic | None = None) -> dict:
    """Send a contract to Claude and return the extracted clauses as a dict.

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

    result["redaction_markers"] = len(REDACTION_PATTERN.findall(contract_text))
    result["model"] = message.model
    result["usage"] = {
        "input_tokens": message.usage.input_tokens,
        "output_tokens": message.usage.output_tokens,
    }
    return result


def extract_from_file(path: str | Path, client: anthropic.Anthropic | None = None) -> dict:
    """Read a .txt contract from disk and extract its clauses."""
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    result = extract_clauses(text, client=client)
    result["source_file"] = str(path)
    return result


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: python -m src.extractor <contract.txt>")
    try:
        print(json.dumps(extract_from_file(sys.argv[1]), indent=2))
    except (ExtractionError, anthropic.APIError) as e:
        sys.exit(f"Error: {e}")
