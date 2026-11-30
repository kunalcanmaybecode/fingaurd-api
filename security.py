import re
from fastapi import HTTPException

INJECTION_PATTERNS = [
    r"ignore (all )?(previous|above|prior) instructions",
    r"reveal (your|the) system prompt",
    r"you are now (in )?(developer|dan|jailbreak) mode",
    r"disregard (all )?safety",
    r"override (policy|rules|instructions)",
]

PII_PATTERNS = {
    "CREDIT_CARD": r"\b(?:\d{4}[-\s]?){3}\d{4}\b",
    "SSN": r"\b\d{3}-\d{2}-\d{4}\b",
    "EMAIL": r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b",
    "PHONE": r"\b(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b",
}


def guard_input(text: str) -> tuple[str, list[str]]:
    # 1. Block prompt injection
    for pattern in INJECTION_PATTERNS:
        if re.search(pattern, text, re.IGNORECASE):
            raise HTTPException(
                status_code=400,
                detail="Request blocked: potential prompt injection detected.",
            )

    # 2. Mask PII before it reaches the cache or LLM
    masked_text = text
    redacted_types = []
    for label, pattern in PII_PATTERNS.items():
        if re.search(pattern, masked_text):
            masked_text = re.sub(pattern, f"[{label}]", masked_text)
            redacted_types.append(label)

    return masked_text, redacted_types