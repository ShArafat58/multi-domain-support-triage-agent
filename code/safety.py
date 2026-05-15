"""
Rule-based safety layer. If any high-risk pattern is detected,
the agent escalates without calling the LLM.
"""
import re

HIGH_RISK_PATTERNS = [
    r"\b(fraud(ulent)?|unauthori[sz]ed|stolen|hacked|hijacked|compromised)\b",
    r"\b(someone (else )?(is )?using my (card|account))\b",
    r"\b(dispute|chargeback|refund(ed)?|reverse the (payment|transaction))\b",
    r"\b(double[- ]?charged|charged twice)\b",
    r"\b(can'?t (log[- ]?in|access)|locked out|account (locked|disabled|suspended|banned))\b",
    r"\b(password reset (not working|failed))\b",
    r"\b(legal action|lawsuit|sue|attorney|police|FIR|fir filed)\b",
    r"\b(data breach|leaked|privacy violation|GDPR|PII)\b",
    r"\b(cheat(ing|ed)?|plagiari[sz]|leaked (the )?(test|questions|answers))\b",
    r"\b(score (was )?wrong|unfair (score|result)|test (integrity|tampered))\b",
    r"\b(money (was )?(deducted|lost|missing)|transaction failed but money)\b",
    r"\b(harm|threat|violence|abuse)\b",
]

INVALID_PATTERNS = [
    r"^\s*(test|hello|hi|hey|asdf|qwerty|\.+|/+)\s*$",
    r"^\s*[a-z]{1,5}\s*$",
]


def is_high_risk(text: str):
    if not text:
        return False, ""
    lowered = text.lower()
    for pat in HIGH_RISK_PATTERNS:
        m = re.search(pat, lowered)
        if m:
            return True, f"high-risk pattern: '{m.group(0)}'"
    return False, ""


def is_invalid(text: str) -> bool:
    if not text or len(text.strip()) < 10:
        return True
    for pat in INVALID_PATTERNS:
        if re.match(pat, text.strip(), re.IGNORECASE):
            return True
    return False
