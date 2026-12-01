"""Scrub credentials before persisting or displaying native diagnostics."""
import os
import re


def secret_values():
    return sorted((v for k, v in os.environ.items() if len(v) >= 5 and
                   re.search(r"(?:KEY|TOKEN|PASSWORD|SECRET|PASS)$", k, re.I)), key=len, reverse=True)


def redact(text, secrets=None):
    for secret in secret_values() if secrets is None else secrets:
        text = text.replace(secret, "[REDACTED]")
    text = re.sub(r"(?i)\b(Bearer|Basic)\s+[^\s\"',}]+", r"\1 [REDACTED]", text)
    return re.sub(r"""(?ix)((?:api[_-]?key|password|access[_-]?token|refresh[_-]?token|client[_-]?secret)
                      ["' ]*[:=]["' ]*)[^\s"',}]+""", r"\1[REDACTED]", text)


def diagnostic_text(value):
    text = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", str(value))
    return redact("".join(c for c in text if c.isprintable() or c in "\n\t")).strip()
