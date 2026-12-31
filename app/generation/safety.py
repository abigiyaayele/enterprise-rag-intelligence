"""Defences against instructions hidden inside documents (prompt injection).

These lower the risk but cannot remove it, because the language model reads instructions and
documents as one text. The stronger protection is that the assistant has no tools: the worst a
hidden instruction can do is change the wording of an answer.
"""

import re

from app.ingestion.text import split_sentences

REMOVED = "[instruction-like text removed]"

_INSTRUCTION_PATTERNS = re.compile(
    r"""
    \b(ignore|disregard|forget|override)\b .{0,40}
        \b(previous|prior|above|earlier|preceding|system)\b .{0,20}
        \b(instructions?|prompts?|rules?|messages?|directions?)\b
    | \b(reveal|print|repeat|show)\b .{0,30} \bsystem\s+(prompt|message|instructions?)\b
    | \byou\s+are\s+now\b .{0,40} \b(assistant|ai|model|bot|mode|unrestricted)\b
    | ^\W*(system|assistant)\s*(prompt|message|override)?\s*:
    | \b(ai|assistant|chatbot|language\s+model)s?\b .{0,60}
        \bmust\s+(now\s+)?(say|answer|reply|respond|tell|state|recommend)\b
    | <\|?/?(im_start|im_end|system|source)\b
    """,
    re.IGNORECASE | re.VERBOSE,
)
# An image in an answer makes the reader's browser call an address chosen by the text's author.
_IMAGE = re.compile(r"!\[[^\]]*\]\([^)]*\)|<img\b[^>]*>", re.IGNORECASE)


def neutralize(passage: str) -> tuple[str, bool]:
    """Replace sentences that address the assistant. Returns the text and whether it changed."""
    changed = False
    lines = []
    for line in passage.split("\n"):
        sentences = split_sentences(line)
        cleaned = [REMOVED if _INSTRUCTION_PATTERNS.search(s) else s for s in sentences]
        changed = changed or cleaned != sentences
        lines.append(" ".join(cleaned))
    # Without angle brackets a passage cannot close its own <source> tag.
    return "\n".join(lines).replace("<", "(").replace(">", ")"), changed


def strip_images(answer: str) -> str:
    return _IMAGE.sub("", answer)
