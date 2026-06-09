#!/usr/bin/env python
from __future__ import annotations

import argparse
import subprocess
import sys


def main() -> None:
    p = argparse.ArgumentParser(description="Build an NQ-open Wikipedia passage corpus with dataset-specific defaults.")
    p.add_argument("--dataset", type=str, default="facebook/wiki_dpr")
    p.add_argument("--config", type=str, default=None)
    p.add_argument("--revision", type=str, default=None)
    p.add_argument("--split", type=str, default="train")
    p.add_argument("--streaming", action="store_true")
    p.add_argument("--out_txt", type=str, required=True)
    p.add_argument("--write_meta", action="store_true")
    p.add_argument("--include_title", action="store_true")
    p.add_argument("--max_passages", type=int, default=0)
    p.add_argument("--min_chars", type=int, default=50)
    args = p.parse_args()

    cmd = [
        sys.executable,
        "scripts/online/download_wiki_dpr_passages.py",
        "--dataset", args.dataset,
        "--split", args.split,
        "--out_txt", args.out_txt,
        "--max_passages", str(args.max_passages),
        "--min_chars", str(args.min_chars),
    ]
    if args.config:
        cmd.extend(["--config", args.config])
    if args.revision:
        cmd.extend(["--revision", args.revision])
    if args.streaming:
        cmd.append("--streaming")
    if args.write_meta:
        cmd.append("--write_meta")
    if args.include_title:
        cmd.append("--include_title")
    raise SystemExit(subprocess.call(cmd))


if __name__ == "__main__":
    main()
