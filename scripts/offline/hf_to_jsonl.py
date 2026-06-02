#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import os
import hashlib
from typing import Any, Dict

try:
    from datasets import load_dataset  # type: ignore
except ImportError as e:  # nice error message
    raise ImportError(
        "The `datasets` library is required to load Hugging Face datasets. "
        "Install it with: pip install datasets"
    ) from e


def get_nested(obj: Any, path: str) -> Any:
    """Get nested field from a dict/list using dot notation.

    Examples:
      - path='question' -> obj['question']
      - path='answers.text.0' -> obj['answers']['text'][0]
    """
    cur = obj
    for part in path.split("."):
        if isinstance(cur, dict):
            if part not in cur:
                raise KeyError(f"Missing key '{part}' in {cur}")
            cur = cur[part]
        elif isinstance(cur, list):
            try:
                idx = int(part)
            except ValueError:
                raise KeyError(f"Expected integer index for list access, got '{part}'")
            if idx < 0 or idx >= len(cur):
                raise IndexError(f"Index {idx} out of range for list of len {len(cur)}")
            cur = cur[idx]
        else:
            raise KeyError(f"Cannot descend into non-container at part '{part}': {cur}")
    return cur


def normalize_triviaqa_answer(row: dict, a_field: str) -> dict:
    """
    Normalize TriviaQA answer structure into a clean gold string.

    Returns:
      {
        "gold": <normalized gold answer>,
        "aliases": [optional alternative answers]
      }
    """
    ans = row.get("answer", None)

    gold = ""
    aliases = []

    # Preferred TriviaQA structure
    if isinstance(ans, dict):
        if ans.get("normalized_value"):
            gold = str(ans["normalized_value"])
        elif ans.get("value"):
            gold = str(ans["value"])

        if isinstance(ans.get("aliases"), list):
            aliases = [str(x) for x in ans["aliases"] if x]

    # Fallback: use configured a_field (e.g. answer.text.0)
    if not gold:
        try:
            a_val = get_nested(row, a_field)
            if isinstance(a_val, (list, tuple)) and a_val:
                gold = str(a_val[0])
            else:
                gold = str(a_val)
        except Exception:
            gold = ""

    return {
        "gold": gold.strip(),
        "aliases": aliases,
    }


def load_config_if_any(path: str | None) -> Dict[str, Any]:
    if not path:
        return {}
    with open(path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"Config file {path} must contain a JSON object.")
    return cfg


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Load a QA dataset from Hugging Face and save as JSONL."
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help=(
            "Optional JSON config file with keys: "
            "dataset, subset, split, q_field, a_field, id_field. "
            "CLI flags override config values."
        ),
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        help="HF dataset name, e.g. 'trivia_qa' or 'hotpot_qa'.",
    )
    parser.add_argument(
        "--subset",
        type=str,
        default=None,
        help="Optional config name / subset, e.g. TriviaQA: 'unfiltered' ; HotpotQA: 'fullwiki'.",
    )
    parser.add_argument(
        "--split",
        type=str,
        default=None,
        help="HF split string, e.g. 'train', 'validation[:5000]'.",
    )
    parser.add_argument(
        "--q_field",
        type=str,
        default=None,
        help="Field path for question (dot notation).",
    )
    parser.add_argument(
        "--q_fields",
        type=str,
        default=None,
        help=(
            "Optional comma-separated list of field paths to concatenate into the question. "
            "Example (SVAMP): --q_fields 'Body,Question'. If provided, overrides --q_field."
        ),
    )
    parser.add_argument(
        "--q_join",
        type=str,
        default=None,
        help="Join string used with --q_fields (default: newline).",
    )
    parser.add_argument(
        "--a_field",
        type=str,
        default=None,
        help="Field path for answer (dot notation).",
    )
    parser.add_argument(
        "--id_field",
        type=str,
        default=None,
        help="Optional field path for id; if None, an integer index is used.",
    )
    parser.add_argument(
        "--keep_fields",
        type=str,
        default=None,
        help=(
            "Optional comma-separated list of additional field paths to copy through "
            "to the output JSONL. The final key uses the last path segment."
        ),
    )
    parser.add_argument(
        "--append_qmark",
        action="store_true",
        help="If set, append '?' to the question if it is missing.",
    )
    parser.add_argument(
        "--id_hash",
        action="store_true",
        help="If set, use md5(question) as the example id.",
    )
    parser.add_argument(
        "--out",
        type=str,
        required=True,
        help="Output JSONL path, e.g. data/raw/hotpotqa_train.jsonl.",
    )

    args = parser.parse_args()

    # merge config with CLI (CLI wins)
    cfg = load_config_if_any(args.config)

    dataset_name = args.dataset or cfg.get("dataset")
    subset = args.subset or cfg.get("subset")
    split = args.split or cfg.get("split", "train")
    q_field = args.q_field or cfg.get("q_field", "question")
    q_fields = args.q_fields or cfg.get("q_fields")
    q_join = args.q_join or cfg.get("q_join") or "\n"
    a_field = args.a_field or cfg.get("a_field", "answer")
    id_field = args.id_field or cfg.get("id_field")
    keep_fields = args.keep_fields or cfg.get("keep_fields", "")
    append_qmark = bool(args.append_qmark or cfg.get("append_qmark", True))
    id_hash = bool(args.id_hash or cfg.get("id_hash", False))

    keep_field_paths = [s.strip() for s in str(keep_fields).split(",") if s.strip()]

    if dataset_name is None:
        raise ValueError("You must provide --dataset or put 'dataset' in config.")

    # Minimal HotpotQA default
    if dataset_name == "hotpot_qa" and not subset:
        subset = "fullwiki"

    # Support split expressions like "train+validation" (concatenate splits explicitly)
    splits = [s.strip() for s in str(split).split("+")] if "+" in str(split) else [split]
    print(f"[hf_to_jsonl] loading dataset={dataset_name}, subset={subset}, split={splits}")
    datasets = [load_dataset(dataset_name, subset, split=s) for s in splits]

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    out_f = open(args.out, "w", encoding="utf-8")

    n = 0
    i = 0
    for ds in datasets:
        for row in ds:
            try:
                if q_fields:
                    parts = []
                    for pth in str(q_fields).split(","):
                        pth = pth.strip()
                        if not pth:
                            continue
                        v = get_nested(row, pth)
                        s = str(v).strip()
                        if s:
                            parts.append(s)
                    q = q_join.join(parts).strip()
                else:
                    q = str(get_nested(row, q_field)).strip()

                if append_qmark:
                    q = q.rstrip()
                    if not q.endswith("?"):
                        q = f"{q}?"

                if id_hash:
                    ex_id = hashlib.md5(q.encode("utf-8")).hexdigest()
                elif id_field:
                    ex_id = str(get_nested(row, id_field))
                else:
                    ex_id = str(i)

                if dataset_name == "hotpot_qa":
                    # HotpotQA answer is already a plain string in HF
                    a = str(get_nested(row, a_field)).strip()
                    aliases = [a] if a else []
                elif dataset_name == "trivia_qa":
                    # TriviaQA behavior unchanged
                    _ = get_nested(row, a_field)  # keep same error behavior
                    ans = normalize_triviaqa_answer(row, a_field)
                    a = ans["gold"]
                    aliases = ans["aliases"]
                else:
                    # Generic QA: support both a single string and a list of acceptable answers.
                    a_val = get_nested(row, a_field)
                    if isinstance(a_val, list):
                        strs = [str(x).strip() for x in a_val if str(x).strip()]
                        a = strs[0] if strs else ""
                        aliases = strs
                    else:
                        a = str(a_val).strip()
                        aliases = [a] if a else []

            except Exception as e:
                print(f"[hf_to_jsonl] skipping row {i} due to error: {e}")
                i += 1
                continue

            obj = {
                "id": ex_id,
                "question": str(q),
                "answer": a,          # clean gold answer ONLY
                "aliases": aliases,   # optional, helpful for eval
            }

            for field_path in keep_field_paths:
                try:
                    v = get_nested(row, field_path)
                except Exception as e:
                    print(f"[hf_to_jsonl] skipping keep_field '{field_path}' on row {i} due to error: {e}")
                    continue
                obj[field_path.split(".")[-1]] = v

            out_f.write(json.dumps(obj, ensure_ascii=False) + "\n")
            n += 1
            i += 1

    out_f.close()
    print(f"[hf_to_jsonl] wrote {n} examples to {args.out}")


if __name__ == "__main__":  # pragma: no cover
    main()
