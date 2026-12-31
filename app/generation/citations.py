"""Check the source numbers that the language model wrote."""

import re

# Matches [1], [1, 2] and [1][2].
_CITATION = re.compile(r"\s?\[(\d{1,3}(?:\s*,\s*\d{1,3})*)\]")


def resolve_citations(answer: str, source_count: int) -> tuple[str, list[int]]:
    """Drop numbers that match no source. Returns the answer and the valid numbers it cites."""
    used: list[int] = []

    def keep_valid(match: re.Match[str]) -> str:
        numbers = [int(n) for n in match[1].split(",")]
        valid = [n for n in numbers if 1 <= n <= source_count]
        used.extend(n for n in valid if n not in used)
        if not valid:
            return ""
        space = " " if match[0][0].isspace() else ""
        return space + "".join(f"[{n}]" for n in valid)

    return _CITATION.sub(keep_valid, answer).strip(), sorted(used)


def remove_citations(answer: str) -> str:
    return _CITATION.sub("", answer).strip()
