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


def _safe_list(x: Any) -> List[Any]:
    return x if isinstance(x, list) else []


def _hotpot_windows(sentences: List[str], window: int, stride: int) -> List[tuple[int, int, str]]:
    clean = [str(s).strip() for s in sentences if str(s).strip()]
    if not clean:
        return []

    if window <= 0 or len(clean) <= window:
        return [(0, len(clean), " ".join(clean).strip())]

    out: List[tuple[int, int, str]] = []
    starts = list(range(0, len(clean), max(1, stride)))
    tail_start = max(0, len(clean) - window)
    if tail_start not in starts:
        starts.append(tail_start)

    seen = set()
    for start in starts:
        if start in seen or start >= len(clean):
            continue
        seen.add(start)
        end = min(start + window, len(clean))
        text = " ".join(clean[start:end]).strip()
        if text:
            out.append((start, end, text))
    return out


def _extract_hotpotqa_context_docs(
    row: Dict[str, Any],
    *,
    sentence_window: int = 5,
    sentence_stride: int = 3,
    prepend_title: bool = True,
) -> List[Dict[str, Any]]:
    docs: List[Dict[str, Any]] = []
    qid = str(row.get("_id", row.get("id", "")))
    q = str(row.get("question", "")).strip()

    ctx = row.get("context", {}) or {}
    titles = _safe_list(ctx.get("title"))
    sentences = _safe_list(ctx.get("sentences"))

    n = min(len(titles), len(sentences))
    for i in range(n):
        title = str(titles[i]).strip()
        sents_i = sentences[i] if isinstance(sentences[i], list) else []
        for start, end, body in _hotpot_windows(
            sents_i,
            window=sentence_window,
            stride=sentence_stride,
        ):
            text = f"{title}. {body}" if prepend_title and title else body
            docs.append(
                {
                    "doc_id": (
                        f"{qid}::ctx::{i}::{start}-{end}::{title}"
                        if title
                        else f"{qid}::ctx::{i}::{start}-{end}"
                    ),
                    "text": text,
                    "title": title,
                    "source": "hotpot_context",
                    "meta": {
                        "source": "hotpot_context",
                        "title": title,
                        "question_id": qid,
                        "question": q,
                        "sent_start": start,
                        "sent_end": end,
                    },
                }
            )
    return docs


def main() -> None:
    p = argparse.ArgumentParser(description="Build a HotpotQA evidence corpus.")
    p.add_argument("--subset", type=str, default="fullwiki")
    p.add_argument("--split", type=str, default="validation")
    p.add_argument("--out_jsonl", type=str, required=True)
    p.add_argument("--out_txt", type=str, required=True)
    p.add_argument("--min_chars", type=int, default=50)
    p.add_argument("--max_rows", type=int, default=None)
    p.add_argument("--max_docs", type=int, default=0)
    p.add_argument("--hotpot_sentence_window", type=int, default=5)
    p.add_argument("--hotpot_sentence_stride", type=int, default=3)
    p.add_argument("--hotpot_prepend_title", action="store_true", default=True)
    p.add_argument("--no_hotpot_prepend_title", dest="hotpot_prepend_title", action="store_false")
    args = p.parse_args()

    ds = load_dataset("hotpot_qa", args.subset or "fullwiki", split=args.split)
    if args.max_rows is not None:
        ds = ds.select(range(min(args.max_rows, len(ds))))

    os.makedirs(os.path.dirname(args.out_jsonl), exist_ok=True)
    os.makedirs(os.path.dirname(args.out_txt), exist_ok=True)

    n_docs = 0
    seen = set()
    stop_early = False

    with open(args.out_jsonl, "w", encoding="utf-8") as fj, open(args.out_txt, "w", encoding="utf-8") as ft:
        for row in ds:
            docs = _extract_hotpotqa_context_docs(
                row,
                sentence_window=args.hotpot_sentence_window,
                sentence_stride=args.hotpot_sentence_stride,
                prepend_title=args.hotpot_prepend_title,
            )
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
                    print(f"[build_hotpotqa_corpus] reached max_docs={args.max_docs}, stopping early")
                    stop_early = True
                    break
            if stop_early:
                break

    print(f"[build_hotpotqa_corpus] wrote {n_docs} docs")


if __name__ == "__main__":
    main()
