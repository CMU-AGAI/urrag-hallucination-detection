#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import os
from typing import Any, Dict, Optional, Set

from datasets import load_dataset


def _extract_squad_context_doc(
    row: Dict[str, Any],
    *,
    prepend_title: bool = False,
    id_field: str = "id",
) -> Optional[Dict[str, Any]]:
    qid = str(row.get(id_field, "")).strip()
    q = str(row.get("question", "")).strip()
    title = str(row.get("title", "")).strip()
    context = str(row.get("context", "")).strip()

    if not qid or not context:
        return None

    text = f"{title}. {context}" if prepend_title and title else context

    return {
        "doc_id": f"{qid}::ctx::{title}" if title else f"{qid}::ctx",
        "text": text,
        "meta": {
            "source": "squad_context",
            "title": title,
            "question_id": qid,
            "question": q,
        },
    }


def _load_filter_ids(qa_jsonl: Optional[str], id_field: str) -> Optional[Set[str]]:
    if not qa_jsonl:
        return None

    ids: Set[str] = set()
    with open(qa_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            ids.add(str(row[id_field]).strip())
    return ids


def main() -> None:
    p = argparse.ArgumentParser(description="Build SQuAD evidence corpus from HF SQuAD.")
    p.add_argument("--split", type=str, default="validation")
    p.add_argument("--qa_jsonl", type=str, default=None, help="Optional QA jsonl of ids to keep.")
    p.add_argument("--id_field", type=str, default="id")
    p.add_argument("--out_jsonl", type=str, required=True)
    p.add_argument("--out_txt", type=str, required=True)
    p.add_argument("--min_chars", type=int, default=1)
    p.add_argument("--max_docs", type=int, default=0)
    p.add_argument("--prepend_title", action="store_true", default=False)
    args = p.parse_args()

    os.makedirs(os.path.dirname(args.out_jsonl) or ".", exist_ok=True)
    os.makedirs(os.path.dirname(args.out_txt) or ".", exist_ok=True)

    filter_ids = _load_filter_ids(args.qa_jsonl, args.id_field)
    if filter_ids is not None:
        print(f"[build_squad_corpus] loaded {len(filter_ids)} filter ids from {args.qa_jsonl}")

    ds = load_dataset("squad", split=args.split)

    seen_texts: Set[str] = set()
    n_rows = 0
    n_docs = 0

    with open(args.out_jsonl, "w", encoding="utf-8") as fj, \
         open(args.out_txt, "w", encoding="utf-8") as ft:

        for row in ds:
            n_rows += 1

            qid = str(row.get(args.id_field, "")).strip()
            if filter_ids is not None and qid not in filter_ids:
                continue

            doc = _extract_squad_context_doc(
                row,
                prepend_title=args.prepend_title,
                id_field=args.id_field,
            )
            if doc is None:
                continue

            text = doc["text"].strip()
            if len(text) < args.min_chars:
                continue

            if text in seen_texts:
                continue
            seen_texts.add(text)

            fj.write(json.dumps(doc, ensure_ascii=False) + "\n")
            ft.write(text.replace("\n", " ").strip() + "\n")
            n_docs += 1

            if args.max_docs and n_docs >= args.max_docs:
                print(f"[build_squad_corpus] reached max_docs={args.max_docs}, stopping early")
                break

    print(f"[build_squad_corpus] wrote {n_docs} docs from split={args.split} (rows_seen={n_rows})")


if __name__ == "__main__":
    main()