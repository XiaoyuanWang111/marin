r"""A name-normalized view of a math statement for dense retrieval.

Inside math regions (`$...$`, `$$...$$`, `\(...\)`, `\[...\]`) every capital ASCII letter is replaced by `A`, `B`,
`C`, ... in order of first appearance over the text, so two statements that differ only in the letters chosen for
their points give the same view. LaTeX command names are kept, and so is the brace argument of the commands in
`KEPT_ARGUMENT` (number sets and words). Small letters, digits and the text outside math are unchanged.

Run the file to execute its three checks.
"""

import re

MATH_OPENER = re.compile(r"\\\\|\\\$|\$\$|\$|\\\(|\\\[")
MATH_CLOSING = {"$$": "$$", "$": "$", r"\(": r"\)", r"\[": r"\]"}
BLANK_LINE = r"\n[ \t]*\n"
# A backslash pair inside math is stepped over; a blank line ends the search for the closing delimiter.
MATH_CLOSER = {
    "$$": re.compile(rf"\\.|\$\$|{BLANK_LINE}", re.S),
    "$": re.compile(rf"\\.|\$|{BLANK_LINE}", re.S),
    r"\(": re.compile(rf"\\\)|\\.|{BLANK_LINE}", re.S),
    r"\[": re.compile(rf"\\\]|\\.|{BLANK_LINE}", re.S),
}
# Inside math: a command name (kept), a control symbol such as `\,` (kept), or a run of ASCII letters.
MATH_PIECE = re.compile(r"\\[A-Za-z]+|\\.|[A-Za-z]+", re.S)
KEPT_ARGUMENT = re.compile(r"\\(?:mathbb|textbf|textit|textrm|text|mbox|mathrm|operatorname)\s*\{")
CANONICAL = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def math_bodies(text: str) -> list[tuple[int, int]]:
    """(start, end) of the body of every math region, left to right; an opener that is never closed is text."""
    bodies: list[tuple[int, int]] = []
    position = 0
    while opener := MATH_OPENER.search(text, position):
        delimiter = opener.group()
        position = opener.end()
        if delimiter not in MATH_CLOSING:  # an escaped backslash or dollar
            continue
        at = opener.end()
        while found := MATH_CLOSER[delimiter].search(text, at):
            if found.group() == MATH_CLOSING[delimiter]:
                bodies.append((opener.end(), found.start()))
                position = found.end()
                break
            if found.group()[0] == "\n":
                break
            at = found.end()
    return bodies


def kept_ranges(body: str) -> list[tuple[int, int]]:
    """(start, end) of the content of every brace argument that follows a `KEPT_ARGUMENT` command."""
    ranges: list[tuple[int, int]] = []
    position = 0
    while match := KEPT_ARGUMENT.search(body, position):
        start = match.end()
        depth, at = 1, start
        while at < len(body) and depth:
            if body[at] == "\\":
                at += 2
                continue
            depth += {"{": 1, "}": -1}.get(body[at], 0)
            at += 1
        end = at - 1 if depth == 0 else len(body)
        ranges.append((start, min(end, len(body))))
        position = max(end, start)
    return ranges


def renamed_view(text: str) -> str:
    """`text` with the capital letters inside math renamed by order of first appearance."""
    names: dict[str, str] = {}

    def piece(match: re.Match) -> str:
        run = match.group()
        if run[0] == "\\":
            return run
        return "".join(
            names.setdefault(letter, CANONICAL[len(names) % len(CANONICAL)]) if letter.isupper() else letter
            for letter in run
        )

    parts, last = [], 0
    for start, end in math_bodies(text):
        parts.append(text[last:start])
        body, cursor = text[start:end], 0
        for kept_start, kept_end in kept_ranges(body):
            parts.append(MATH_PIECE.sub(piece, body[cursor:kept_start]))
            parts.append(body[kept_start:kept_end])
            cursor = kept_end
        parts.append(MATH_PIECE.sub(piece, body[cursor:]))
        last = end
    parts.append(text[last:])
    return "".join(parts)


if __name__ == "__main__":
    left = "In triangle $ABC$, let $D$ be the midpoint of $BC$ and let $\\angle BAD = 30^\\circ$."
    right = "In triangle $PQR$, let $S$ be the midpoint of $QR$ and let $\\angle QPS = 30^\\circ$."
    assert renamed_view(left) == renamed_view(right) == left
    sets = "Find all $f:\\mathbb{R}\\to\\mathbb{R}$ with $f(X)=\\text{Area}(XYZ)$."
    assert renamed_view(sets) == "Find all $f:\\mathbb{R}\\to\\mathbb{R}$ with $f(A)=\\text{Area}(ABC)$."
    plain = "Find the number of positive integers N below 100 whose digits sum to 10."
    assert renamed_view(plain) == plain
    print("3 checks passed")
