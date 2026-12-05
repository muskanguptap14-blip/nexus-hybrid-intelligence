"""Evidence extraction for NEXUS.

Finds suspicious indicators (links, urgency, credential requests, financial
actions, account threats) in a message and reports exactly where they occur.

Findings are *evidence*, not a verdict: a legitimate bank message can also
contain a URL or mention an OTP. Risk scoring belongs to a later stage.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Iterable


@dataclass(frozen=True)
class EvidenceRule:
    """A named detection rule: a compiled pattern plus a human explanation."""

    pattern: re.Pattern[str]
    explanation: str


@dataclass(frozen=True)
class Evidence:
    """A single finding, with character offsets for UI highlighting."""

    category: str
    text: str
    explanation: str
    start: int
    end: int


def _rule(pattern: str, explanation: str) -> EvidenceRule:
    return EvidenceRule(re.compile(pattern, re.IGNORECASE), explanation)


EVIDENCE_RULES: dict[str, EvidenceRule] = {
    "url": _rule(
        r"\b(?:https?://|www\.)\S+",
        "The message contains a web link that should be checked.",
    ),
    "urgency": _rule(
        r"\b(?:urgent(?:ly)?|immediately|act\s+fast|now)\b",
        "The message uses urgency to pressure the reader into acting quickly.",
    ),
    "credential_request": _rule(
        r"\b(?:password|otp|pin|cvv|passcode)\b",
        "The message mentions a credential or security code.",
    ),
    "financial_action": _rule(
        r"\b(?:payments?|transfers?|bank\s+account|refunds?|fees?)\b",
        "The message refers to a payment or a financial action.",
    ),
    "account_threat": _rule(
        r"\baccount\s+(?:is\s+|has\s+been\s+)?"
        r"(?:blocked|suspended|locked|closed|compromised|deactivated)\b",
        "The message warns that an account has a problem or will be restricted.",
    ),
}


def extract_evidence(message: str) -> list[Evidence]:
    """Return every rule match in ``message``, ordered by position."""
    if not isinstance(message, str):
        raise TypeError("Message must be a string")

    findings = [
        Evidence(
            category=category,
            text=match.group(),
            explanation=rule.explanation,
            start=match.start(),
            end=match.end(),
        )
        for category, rule in EVIDENCE_RULES.items()
        for match in rule.pattern.finditer(message)
    ]
    return sorted(findings, key=lambda e: (e.start, e.end))


def count_distinct_categories(evidence: Iterable[Evidence]) -> int:
    """Count how many different categories appear in the findings."""
    return len({finding.category for finding in evidence})


def main() -> None:
    samples = {
        "A": "URGENT! Your bank account is blocked. Verify now.",
        "B": "Hey, are we meeting for lunch tomorrow?",
        "C": "Your OTP is 123456. Do not share it with anyone.",
    }

    for name, message in samples.items():
        evidence = extract_evidence(message)
        print(f"\nMessage {name}: {message}")
        print(f"Distinct categories: {count_distinct_categories(evidence)}")

        if not evidence:
            print("  No evidence found.")
            continue

        for finding in evidence:
            print(
                f"  [{finding.category}] {finding.text!r} "
                f"at {finding.start}-{finding.end}"
            )
            print(f"      {finding.explanation}")

    # Findings are plain dataclasses, so they convert to dicts (e.g. for a UI).
    print("\nAs dict:", asdict(extract_evidence(samples["C"])[0]))


if __name__ == "__main__":
    main()