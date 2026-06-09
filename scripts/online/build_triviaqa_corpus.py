#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import os
from typing import Any, Dict, List

try:
    from datasets import load_dataset  # type: ignore
except ImportError as e:
    raise ImportError("pip install datasets") from e


def _extract_triviaqa_context_docs(row: Dict[str, Any]) -> List[Dict[str, Any]]:
    docs: List[Dict[str, Any]] = []
    qid = str(row.get("question_id", row.get("qid", row.get("id", ""))))
    q = str(row.get("question", "")).strip()

    def _add_docs(items: Any, source: str) -> None:
        if not isinstance(items, list):
            return
        for i, it in enumerate(items):
            if not isinstance(it, dict):
                continue
            title = str(it.get("title", "")).strip()
            text = str(it.get("context", "")).strip()
            if not text:
                text = str(it.get("wiki_context", it.get("search_context", ""))).strip()
            if not text:
                continue
            docs.append(
                {
                    "doc_id": f"{qid}::ctx::{source}::{i}::{title}" if title else f"{qid}::ctx::{source}::{i}",
                    "text": text,
                    "meta": {
                        "source": source,
                        "title": title,
                        "question_id": qid,
                        "question": q,
                    },
                }
            )

    sr = row.get("search_results", {}) or {}
    ep = row.get("entity_pages", {}) or {}
    _add_docs(sr.get("search_context"), "trivia_search")
    _add_docs(ep.get("wiki_context"), "trivia_wiki")
    return docs


def main() -> None:
    p = argparse.ArgumentParser(description="Build a TriviaQA evidence corpus.")
    p.add_argument("--subset", type=str, default="unfiltered")
    p.add_argument("--split", type=str, default="validation")
    p.add_argument("--out_jsonl", type=str, required=True)
    p.add_argument("--out_txt", type=str, required=True)
    p.add_argument("--min_chars", type=int, default=50)
    p.add_argument("--max_rows", type=int, default=None)
    p.add_argument("--max_docs", type=int, default=0)
    args = p.parse_args()

    ds = load_dataset("trivia_qa", args.subset, split=args.split)
    if args.max_rows is not None:
        ds = ds.select(range(min(args.max_rows, len(ds))))

    os.makedirs(os.path.dirname(args.out_jsonl), exist_ok=True)
    os.makedirs(os.path.dirname(args.out_txt), exist_ok=True)

    n_docs = 0
    seen = set()
    stop_early = False

    with open(args.out_jsonl, "w", encoding="utf-8") as fj, open(args.out_txt, "w", encoding="utf-8") as ft:
        for row in ds:
            docs = _extract_triviaqa_context_docs(row)
            for d in docs:
                text = d["text"].strip()
                if len(text) < args.min_chars:
                    continue
                key = (d["meta"]["source"], text)
                if key in seen:
                    continue
                seen.add(key)
                fj.write(json.dumps(d, ensure_ascii=False) + "\n")
                ft.write(text.replace("\n", " ").strip() + "\n")
                n_docs += 1
                if args.max_docs and n_docs >= args.max_docs:
                    print(f"[build_triviaqa_corpus] reached max_docs={args.max_docs}, stopping early")
                    stop_early = True
                    break
            if stop_early:
                break

    print(f"[build_triviaqa_corpus] wrote {n_docs} docs")


if __name__ == "__main__":
    main()
