"""Split an eCFR section (XML) into one chunk per numbered paragraph.

CFR paragraph levels: (a) -> (1) -> (i) -> (A).
Two traps handled here:
  * one XML paragraph can open two levels, after an italic heading that ends
    with a dash or a full stop: "(c) <I>Heading.</I> (1) Text"
  * "(i)" is either roman one or the letter after (h)
"""
from __future__ import annotations

import hashlib
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

CONFIG = Path(__file__).resolve().parents[2] / "config"

SECTIONS = {
    "1005.11": {
        "regulation": "Reg E",
        "url": "https://www.ecfr.gov/current/title-12/chapter-X/part-1005/subpart-A/section-1005.11",
    },
    "1026.13": {
        "regulation": "Reg Z",
        "url": "https://www.ecfr.gov/current/title-12/chapter-X/part-1026/subpart-B/section-1026.13",
    },
}

ROMAN = ["i", "ii", "iii", "iv", "v", "vi", "vii", "viii", "ix", "x", "xi", "xii"]
MARKER = re.compile(r"^\(([a-z]{1,4}|[A-Z]|\d{1,2})\)\s*")


def lookup_product(product: str) -> dict | None:
    table = json.loads((CONFIG / "product_lookup.json").read_text(encoding="utf-8"))
    for prefix, value in table["products"].items():
        if product.startswith(prefix) and "prepaid" not in product.lower():
            return value
    return None


def _clean(text: str) -> str:
    return " ".join(text.split())


def italic_headings(element) -> list[str]:
    """Text of the italic tags, which eCFR uses for paragraph headings."""
    return [_clean("".join(i.itertext())) for i in element.iter("I")]


def leading_markers(text: str, headings: list[str] = ()):
    """Return ([(marker, heading_after_it)], body_text).

    A second marker is split off only when it comes directly after the first
    one, or directly after an italic heading (with or without a dash). A
    reference such as "see paragraph (1)" in running text is left alone.
    """
    found, rest = [], text.strip()
    while True:
        m = MARKER.match(rest)
        if not m:
            break
        token = m.group(1)
        # a second marker in the same paragraph must open a new level
        if found and token not in ("1", "i", "A"):
            break
        rest = rest[m.end():]
        title = ""
        for heading in headings:
            if heading and rest.startswith(heading):
                after = rest[len(heading):].lstrip(" \u2014\u2013")
                next_marker = MARKER.match(after)
                if next_marker and next_marker.group(1) in ("1", "i", "A"):
                    title, rest = heading.rstrip("\u2014\u2013 "), after
                    break
        found.append((token, title))
    return found, rest.strip()


def _level(token: str, stack: list, next_token: str | None) -> int:
    if token.isdigit():
        return 1
    if token.isupper():
        return 3
    letter = stack[0] if stack else None
    next_letter = chr(ord(letter) + 1) if letter else "a"
    if token == "i" and next_letter == "i":
        if len(stack) < 2:
            return 0                      # nothing a roman could sit under
        return 2 if next_token == "ii" else 0
    if len(stack) >= 2 and token in ROMAN:
        return 2
    if len(token) == 1:
        return 0
    raise ValueError(f"Cannot place marker ({token}) after {stack}")


def parse_section(xml_text: str, section: str, source_date: str) -> list[dict]:
    meta = SECTIONS[section]
    root = ET.fromstring(xml_text)
    paragraphs = []
    for element in root.iter():
        if element.tag == "P" or element.tag.startswith("FP"):
            text = _clean("".join(element.itertext()))
            if text:
                paragraphs.append((text, italic_headings(element)))
    parsed = [leading_markers(text, headings) for text, headings in paragraphs]
    flat = [m[0] for markers, _ in parsed for m in markers]

    chunks, stack, seen, position = [], [], {}, 0
    for (raw, _), (markers, body) in zip(paragraphs, parsed):
        if not markers:                    # unnumbered text belongs to the one above
            if chunks:
                chunks[-1]["text"] += " " + raw
            continue
        for index, (token, heading) in enumerate(markers):
            position += 1
            following = flat[position] if position < len(flat) else None
            level = _level(token, stack, following)
            if level > len(stack):
                raise ValueError(f"Skipped a level at ({token}) after {stack}")
            stack = stack[:level] + [token]
            own = body if index == len(markers) - 1 else ""
            paragraph_id = section + "".join(f"({t})" for t in stack)
            if paragraph_id in seen:
                raise ValueError(f"Duplicate paragraph ID {paragraph_id}")
            chunk = {
                "paragraph_id": paragraph_id,
                "regulation": meta["regulation"],
                "section": section,
                "text": " ".join(x for x in (heading, own) if x),
                "url": f"{meta['url']}#p-{paragraph_id}",
                "source_date": source_date,
            }
            seen[paragraph_id] = chunk
            chunks.append(chunk)

    for chunk in chunks:
        parents, current = [], chunk["paragraph_id"]
        while current != section:
            current = current[: current.rindex("(")]
            if current in seen:
                parents.insert(0, seen[current]["text"])
        context = " ".join(p[:300] for p in parents if p)
        chunk["search_text"] = f"{context} {chunk['text']}".strip()
        chunk["content_hash"] = hashlib.sha256(chunk["text"].encode()).hexdigest()[:16]
    return chunks
