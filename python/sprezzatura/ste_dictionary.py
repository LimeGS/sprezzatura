"""Read the first column of Issue 9 in memory. Do not distribute the index."""

import hashlib
import io
import logging
import re
import urllib.request
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

SOURCE = "https://www.asd-ste100.org/assets/files/ASD-STE100_ISSUE9.pdf"
SHA256 = "d1f4ea9e7cd6e46b47aa9057209f99e78c0e9cfc4e27a5b07895b05c1a166431"
PAGES = range(149, 435)
POS = re.compile(r"\((v|n|adj|adv|prep|conj|pron|art|prefix)\),?$")


@dataclass(frozen=True)
class Entry:
    word: str
    approved: bool
    pos: str
    page: int
    forms: tuple[str, ...]


def column(pages: Iterable[tuple[int, str]]) -> list[tuple[int, str]]:
    cells = []
    for page, text in pages:
        if "(part of speech)" not in text:
            raise ValueError(f"Missing dictionary heading at PDF page {page}")
        for line in text.splitlines():
            if page == 264 and line.startswith(" BEST)"):
                line = line.lstrip()
            if (
                not line
                or line[0].isspace()
                or line.startswith(
                    ("Issue ", "Page ", "2025-", "Word  ", "(part of speech)")
                )
            ):
                continue
            cells.append((page, re.split(r"  +", line)[0]))
    return cells


def entries(cells: list[tuple[int, str]]) -> list[Entry]:
    rows = []
    i = 0
    while i < len(cells):
        page, cell = cells[i]
        i += 1
        if cell.endswith("-"):
            cell = cell[:-1] + cells[i][1]
            i += 1
        if (
            not POS.search(cell)
            and i < len(cells)
            and (
                POS.fullmatch(cells[i][1])
                or (page in (187, 341) or (page == 223 and cells[i][1] == "OF (prep)"))
                and POS.search(cells[i][1])
            )
        ):
            cell += " " + cells[i][1]
            i += 1
        match = POS.search(cell)
        if match or (page, cell) in ((254, "FOR EXAMPLE"), (394, "such as")):
            name = cell[: match.start()].strip() if match else cell
            pos = match[1] if match else "phrase"
            approved = name[0].isupper()
            if "(or " in name:
                name = name.replace(" (or ", ", ").rstrip(")")
            if "(" in name:
                variant = name.split("(")[1].strip(" )")
                name = variant if " " in variant else name.split(" (")[0]
            rows.append((page, name, approved, pos, []))
        else:
            if not rows or not rows[-1][2] or not cell.replace("(also ", "").isupper():
                raise ValueError(f"Unexpected continuation on PDF page {page}: {cell}")
            rows[-1][-1].append(cell)
    result = []
    for page, name, approved, pos, more in rows:
        forms = [
            s.strip(" ()").lower()
            for c in [name, *more]
            for s in c.replace("(also ", "").split(",")
            if s.strip()
        ]
        result.append(Entry(forms[0], approved, pos, page, tuple(dict.fromkeys(forms))))
    return result


def source_bytes(pdf: Path) -> bytes:
    if pdf.is_file():
        data = pdf.read_bytes()
    else:
        with urllib.request.urlopen(SOURCE, timeout=30) as response:
            data = response.read(5_000_000)
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError(f"Expected Issue 9 ({SHA256}) from {SOURCE}")
    return data


def dictionary(pdf: Path) -> list[Entry]:
    from pypdf import PdfReader

    logging.getLogger("pypdf").setLevel(logging.ERROR)
    reader = PdfReader(io.BytesIO(source_bytes(pdf)))
    words = entries(
        column(
            (n, reader.pages[n - 1].extract_text(extraction_mode="layout"))
            for n in PAGES
        )
    )
    if (
        Counter(row.approved for row in words) != {True: 879, False: 1319}
        or hashlib.sha256(repr(words).encode()).hexdigest()
        != "0834bfdcd8071584edb08e566b4c82c0413015c9ed4ea55a18b4ab626f4681b1"
    ):
        raise ValueError(
            "Issue 9 column extraction changed. Inspect all pages before use."
        )
    return words
