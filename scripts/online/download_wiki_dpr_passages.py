#!/usr/bin/env python
"""
Create a Wikipedia passage corpus file (one passage per line) from Hugging Face.

This is intended for NQ-open style open-domain QA where the QA dataset does not
ship gold contexts. A standard choice is the DPR Wikipedia passages corpus
(Dec 20, 2018 dump) exposed via the HF dataset `facebook/wiki_dpr`.

WARNING:
  - The full corpus is very large (~21M passages). Writing `data/corpus/wiki_passages.txt`
    will take a long time and lots of disk.
  - Use --max_passages for a smaller, cheaper smoke test.

Output format:
  - one passage per line (optionally prefixed with title)
"""

from __future__ import annotations

import argparse
import os
import json
from typing import List

try:
    from datasets import load_dataset  # type: ignore
    from datasets import get_dataset_config_names  # type: ignore
except ImportError as e:  # pragma: no cover
    raise ImportError("pip install datasets") from e


def _norm_line(s: str) -> str:
    return " ".join((s or "").replace("\t", " ").replace("\n", " ").split()).strip()

def _choose_default_config(config_names: List[str]) -> str:
    """
    Pick a sensible default config for `facebook/wiki_dpr` that avoids embeddings/index.

    HF config naming for this dataset is typically:
      psgs_w100.<embeddings_name>.<index_name>[.no_embeddings]
    We prefer a no-embeddings + no-index variant if available.
    """
    preferred = [
        "psgs_w100.nq.no_index.no_embeddings",
        "psgs_w100.multiset.no_index.no_embeddings",
        "psgs_w100.nq.no_embeddings",
        "psgs_w100.multiset.no_embeddings",
    ]
    for name in preferred:
        if name in config_names:
            return name

    # broader heuristics
    for name in config_names:
        if name.startswith("psgs_w100.") and ("no_embeddings" in name) and ("no_index" in name):
            return name
    for name in config_names:
        if name.startswith("psgs_w100.") and ("no_embeddings" in name) and (".nq." in name):
            return name
    for name in config_names:
        if name.startswith("psgs_w100.") and ("no_embeddings" in name):
            return name

    # fallback
    return config_names[0] if config_names else "psgs_w100.nq.no_embeddings"


def main() -> None:
    p = argparse.ArgumentParser(description="Download/export DPR Wikipedia passages to a text corpus file.")
    p.add_argument(
        "--dataset",
        type=str,
        default="facebook/wiki_dpr",
        help="HF dataset repo id (default: facebook/wiki_dpr).",
    )
    p.add_argument(
        "--config",
        type=str,
        default=None,
        help=(
            "HF dataset config/subset. If omitted, this script auto-selects a no-embeddings config "
            "(preferably also no-index) from the available HF config names."
        ),
    )
    p.add_argument(
        "--revision",
        type=str,
        default=None,
        help="Optional HF dataset revision (commit SHA / tag) for reproducibility.",
    )
    p.add_argument(
        "--split",
        type=str,
        default="train",
        help="HF split (default: train).",
    )
    p.add_argument(
        "--streaming",
        action="store_true",
        help="Stream from HF instead of downloading full dataset first.",
    )
    p.add_argument(
        "--out_txt",
        type=str,
        default="data/corpus/wiki_passages.txt",
        help="Output text corpus path (one passage per line).",
    )
    p.add_argument(
        "--write_meta",
        action="store_true",
        help="Write a small JSON metadata sidecar '<out_txt>.meta.json' describing dataset/config/split/revision.",
    )
    p.add_argument(
        "--include_title",
        action="store_true",
        help="Prefix each passage with '<title>: <text>'.",
    )
    p.add_argument(
        "--max_passages",
        type=int,
        default=0,
        help="Stop after writing N passages (0 = no limit).",
    )
    p.add_argument(
        "--min_chars",
        type=int,
        default=50,
        help="Drop passages shorter than this.",
    )
    args = p.parse_args()

    os.makedirs(os.path.dirname(args.out_txt) or ".", exist_ok=True)

    config = args.config
    if not config:
        try:
            names = get_dataset_config_names(args.dataset)
        except RuntimeError as e:
            msg = str(e)
            if "Dataset scripts are no longer supported" in msg:
                raise RuntimeError(
                    "Your installed `datasets` version does not support script-based datasets like "
                    "`facebook/wiki_dpr`. Pin to a 2.x release.\n\n"
                    "Recommended (inside your venv):\n"
                    "  pip install 'datasets==2.19.2'\n\n"
                    "Then rerun this command."
                ) from e
            raise

        config = _choose_default_config(list(names))
        print(f"[download_wiki_dpr_passages] auto-selected config={config!r} from {len(names)} configs")

    print(
        f"[download_wiki_dpr_passages] loading dataset={args.dataset} config={config} "
        f"split={args.split} streaming={bool(args.streaming)} revision={args.revision or 'None'}"
    )
    try:
        ds = load_dataset(
            args.dataset,
            config,
            split=args.split,
            streaming=bool(args.streaming),
            revision=args.revision,
        )
    except RuntimeError as e:
        msg = str(e)
        if "Dataset scripts are no longer supported" in msg:
            raise RuntimeError(
                "Your installed `datasets` version does not support script-based datasets like "
                "`facebook/wiki_dpr`. Pin to a 2.x release.\n\n"
                "Recommended (inside your venv):\n"
                "  pip install 'datasets==2.19.2'\n\n"
                "Then rerun this command."
            ) from e
        raise

    # Basic expectation for facebook/wiki_dpr configs:
    # fields include: id, title, text (and maybe embeddings)
    n = 0
    with open(args.out_txt, "w", encoding="utf-8") as f:
        for row in ds:
            title = _norm_line(str(row.get("title", "") or ""))
            text = _norm_line(str(row.get("text", "") or ""))
            if not text or len(text) < int(args.min_chars):
                continue

            line = f"{title}: {text}" if (args.include_title and title) else text
            f.write(line + "\n")
            n += 1

            if n % 10000 == 0:
                print(f"[download_wiki_dpr_passages] wrote {n} passages...")

            if args.max_passages and n >= int(args.max_passages):
                break

    print(f"[download_wiki_dpr_passages] done: wrote {n} passages to {args.out_txt}")
    if args.max_passages and n < int(args.max_passages):
        print("[download_wiki_dpr_passages] WARNING: reached end of dataset before max_passages.")

    if args.write_meta:
        meta_path = args.out_txt + ".meta.json"
        meta = {
            "dataset": args.dataset,
            "config": config,
            "split": args.split,
            "revision": args.revision,
            "streaming": bool(args.streaming),
            "include_title": bool(args.include_title),
            "max_passages": int(args.max_passages),
            "min_chars": int(args.min_chars),
            "n_written": int(n),
        }
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2, ensure_ascii=False)
        print(f"[download_wiki_dpr_passages] wrote metadata: {meta_path}")


if __name__ == "__main__":  # pragma: no cover
    main()
