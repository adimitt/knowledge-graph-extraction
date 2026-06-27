"""
Step 1 — EPUB → Chapter JSON
==============================
Parses an EPUB file and writes one JSON file per chapter into an output folder.

Each JSON has the shape:
{
    "chapter_no": 1,
    "novel_name": "My Novel",
    "chapter_title": "Prologue",
    "content": [
        {"paragraph_no": 1, "text": "It was a dark and stormy night."},
        {"paragraph_no": 2, "text": "..."}
    ]
}

Usage:
    python epub_to_json.py <path_to_epub> [output_folder]

Dependencies:
    pip install ebooklib beautifulsoup4 lxml
"""

import json
import os
import re
import sys

import ebooklib
from bs4 import BeautifulSoup
from ebooklib import epub


# ──────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────

def slugify(text: str) -> str:
    """Turn any string into a safe filename fragment."""
    text = text.lower().strip()
    text = re.sub(r"[^\w\s-]", "", text)
    text = re.sub(r"[\s_-]+", "_", text)
    return text[:60]  # cap length


def extract_paragraphs(html_content: str) -> list[dict]:
    """
    Parse the HTML of a chapter and return a list of paragraph dicts.
    Skips empty / whitespace-only paragraphs.
    """
    soup = BeautifulSoup(html_content, "lxml")

    # ebooklib sometimes stores text in <p>, <div>, or custom tags like <sent>
    # We grab all visible text nodes grouped by block-level elements.
    paragraphs = []
    para_index = 1

    # Prefer explicit <p> tags; fall back to collecting all text blocks
    blocks = soup.find_all(["p", "div", "sent"])

    # If there are no block tags at all, treat the whole body as one paragraph
    if not blocks:
        text = soup.get_text(separator=" ", strip=True)
        if text:
            paragraphs.append({"paragraph_no": 1, "text": text})
        return paragraphs

    seen_texts = set()
    for block in blocks:
        # Skip nested blocks already captured by a parent (avoid duplicates)
        if block.find_parent(["p", "div", "sent"]):
            continue

        text = block.get_text(separator=" ", strip=True)
        if not text or text in seen_texts:
            continue

        seen_texts.add(text)
        paragraphs.append({"paragraph_no": para_index, "text": text})
        para_index += 1

    return paragraphs


def _ordered_document_items(book) -> list:
    """Return document items in READING order.

    ebooklib's get_items_of_type yields MANIFEST order, which is frequently scrambled (e.g. ORV's
    files come out as chap_00340, chap_00463, chap_00087 ...). Assigning chapter_no over that order
    silently mis-numbers every chapter and destroys all downstream continuity. We instead follow the
    epub SPINE (the declared reading order); for anything the spine misses we fall back to sorting by
    the numeric token in the file name (chap_00012.xhtml -> 12).
    """
    docs = {item.get_id(): item for item in book.get_items_of_type(ebooklib.ITEM_DOCUMENT)}

    def _num_key(it):
        nums = re.findall(r"(\d+)", it.get_name() or "")
        return int(nums[-1]) if nums else 1_000_000

    ordered, seen = [], set()
    for entry in (book.spine or []):
        idref = entry[0] if isinstance(entry, (tuple, list)) else entry
        item = docs.get(idref)
        if item is not None and item.get_id() not in seen:
            ordered.append(item)
            seen.add(item.get_id())

    # If the spine covered (almost) nothing, trust numeric filename order entirely.
    if len(ordered) < len(docs) // 2:
        return sorted(docs.values(), key=_num_key)

    # Otherwise keep spine order and append any spine-less stragglers in numeric order.
    leftover = sorted((it for iid, it in docs.items() if iid not in seen), key=_num_key)
    return ordered + leftover


def get_chapter_title(item: epub.EpubHtml, fallback: str) -> str:
    """Extract a human-readable chapter title from the item."""
    # Try the item's own title attribute first
    if item.title and item.title.strip():
        return item.title.strip()

    # Try the first <h1>–<h4> in the HTML
    soup = BeautifulSoup(item.get_body_content(), "lxml")
    for tag in ["h1", "h2", "h3", "h4"]:
        heading = soup.find(tag)
        if heading:
            text = heading.get_text(strip=True)
            if text:
                return text

    return fallback


# ──────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────

def epub_to_json(epub_path: str, output_dir: str = "chapters_json") -> None:
    if not os.path.isfile(epub_path):
        print(f"[ERROR] File not found: {epub_path}")
        sys.exit(1)

    os.makedirs(output_dir, exist_ok=True)

    book = epub.read_epub(epub_path)
    novel_name = book.get_metadata("DC", "title")
    novel_name = novel_name[0][0] if novel_name else os.path.splitext(os.path.basename(epub_path))[0]

    print(f"Novel : {novel_name}")
    print(f"Output: {output_dir}/\n")

    # Collect document items in TRUE reading order (spine-first; numeric-filename fallback).
    chapter_items = _ordered_document_items(book)

    chapter_no = 0
    skipped = 0

    for item in chapter_items:
        html = item.get_body_content()
        if not html:
            skipped += 1
            continue

        paragraphs = extract_paragraphs(html)

        # Skip items that are purely navigation / TOC pages (very few paragraphs)
        if len(paragraphs) < 2:
            skipped += 1
            continue

        chapter_no += 1
        title = get_chapter_title(item, fallback=f"Chapter {chapter_no}")

        chapter_data = {
            "chapter_no": chapter_no,
            "novel_name": novel_name,
            "chapter_title": title,
            "content": paragraphs,
        }

        filename = f"{chapter_no:04d}_{slugify(title)}.json"
        filepath = os.path.join(output_dir, filename)

        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(chapter_data, f, ensure_ascii=False, indent=2)

        print(f"  [{chapter_no:>4}] {title}  ({len(paragraphs)} paragraphs)  →  {filename}")

    print(f"\nDone. {chapter_no} chapters written, {skipped} items skipped.")
    print(f"Output folder: {os.path.abspath(output_dir)}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python epub_to_json.py <epub_file> [output_folder]")
        sys.exit(1)

    epub_file = sys.argv[1]
    out_folder = sys.argv[2] if len(sys.argv) > 2 else "chapters_json"

    epub_to_json(epub_file, out_folder)
