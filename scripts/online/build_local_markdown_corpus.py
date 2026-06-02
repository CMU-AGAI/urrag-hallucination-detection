#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Iterable, List


HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s+(.*)$")
PAGE_RE = re.compile(r"^\s*##\s+Page\s+\d+\s*$", re.IGNORECASE)
TAG_RE = re.compile(r"</?(?:header|footer|table|tr|td|th|br)\b[^>]*>", re.IGNORECASE)
IMG_RE = re.compile(r"&lt;img&gt;.*?&lt;/img&gt;", re.IGNORECASE | re.DOTALL)
HTML_ENTITY_REPLACEMENTS = {
    "&lt;": "<",
    "&gt;": ">",
    "&amp;": "&",
}


def _clean_text(text: str) -> str:
    text = IMG_RE.sub(" ", text)
    text = TAG_RE.sub(" ", text)
    for src, dst in HTML_ENTITY_REPLACEMENTS.items():
        text = text.replace(src, dst)
    text = text.replace("•", "-")
    text = text.replace("<br>", " ")
    text = re.sub(r"`+", "", text)
    text = re.sub(r"\*\*(.*?)\*\*", r"\1", text)
    text = re.sub(r"\*(.*?)\*", r"\1", text)
    text = re.sub(r"^\s*[-*]\s+", "", text, flags=re.MULTILINE)
    text = re.sub(r"^\s*\d+\.\s+", "", text, flags=re.MULTILINE)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _iter_sections(lines: Iterable[str]) -> Iterable[tuple[str, str]]:
    current_title = ""
    buffer: List[str] = []

    def flush() -> Iterable[tuple[str, str]]:
        nonlocal buffer
        body = _clean_text("\n".join(buffer))
        buffer = []
        if body:
            yield current_title, body

    for raw in lines:
        line = raw.rstrip("\n")
        if not line.strip() or line.strip() == "---":
            continue
        if PAGE_RE.match(line):
            yield from flush()
            continue
        heading_match = HEADING_RE.match(line)
        if heading_match:
            yield from flush()
            current_title = heading_match.group(1).strip()
            continue
        buffer.append(line)

    yield from flush()


def _chunk_words(text: str, max_words: int, overlap_words: int) -> List[str]:
    words = text.split()
    if not words:
        return []
    if len(words) <= max_words:
        return [" ".join(words)]

    chunks: List[str] = []
    step = max(1, max_words - overlap_words)
    start = 0
    while start < len(words):
        end = min(len(words), start + max_words)
        chunk = " ".join(words[start:end]).strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(words):
            break
        start += step
    return chunks


def build_docs(input_dir: Path, max_words: int, overlap_words: int, min_words: int) -> List[dict]:
    docs: List[dict] = []

    for path in sorted(input_dir.glob("*.md")):
        source_title = path.stem.replace("_", " ").strip()
        text = path.read_text(encoding="utf-8")
        sections = list(_iter_sections(text.splitlines()))
        for sec_idx, (section_title, section_body) in enumerate(sections):
            prefix_parts = [source_title]
            if section_title:
                prefix_parts.append(section_title)
            prefix = ". ".join(part for part in prefix_parts if part).strip()
            for chunk_idx, chunk in enumerate(_chunk_words(section_body, max_words, overlap_words)):
                if len(chunk.split()) < min_words:
                    continue
                text_out = f"{prefix}. {chunk}" if prefix else chunk
                docs.append(
                    {
                        "doc_id": f"{path.stem}::{sec_idx}::{chunk_idx}",
                        "text": text_out.strip(),
                        "meta": {
                            "source_file": path.name,
                            "title": source_title,
                            "section_title": section_title,
                        },
                    }
                )
    return docs


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a one-doc-per-line corpus from local markdown files.")
    parser.add_argument("--input_dir", required=True, help="Directory containing .md files.")
    parser.add_argument("--out_txt", required=True, help="Output text corpus path.")
    parser.add_argument("--out_jsonl", default=None, help="Optional metadata JSONL output path.")
    parser.add_argument("--max_words", type=int, default=180)
    parser.add_argument("--overlap_words", type=int, default=30)
    parser.add_argument("--min_words", type=int, default=20)
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    if not input_dir.is_dir():
        raise SystemExit(f"Input directory not found: {input_dir}")

    docs = build_docs(input_dir, args.max_words, args.overlap_words, args.min_words)
    out_txt = Path(args.out_txt)
    out_txt.parent.mkdir(parents=True, exist_ok=True)
    out_txt.write_text("".join(doc["text"].replace("\n", " ").strip() + "\n" for doc in docs), encoding="utf-8")

    if args.out_jsonl:
        out_jsonl = Path(args.out_jsonl)
        out_jsonl.parent.mkdir(parents=True, exist_ok=True)
        with out_jsonl.open("w", encoding="utf-8") as f:
            for doc in docs:
                f.write(json.dumps(doc, ensure_ascii=False) + "\n")

    print(f"[build_local_markdown_corpus] wrote {len(docs)} docs")
    print(f"[build_local_markdown_corpus] txt={out_txt}")
    if args.out_jsonl:
        print(f"[build_local_markdown_corpus] jsonl={args.out_jsonl}")


if __name__ == "__main__":
    main()
