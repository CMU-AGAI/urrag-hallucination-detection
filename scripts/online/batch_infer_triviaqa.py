#!/usr/bin/env python
# scripts/online/batch_infer_triviaqa.py

"""
CUDA_VISIBLE_DEVICES=0 python scripts/online/batch_infer_triviaqa.py \
  --cheap_policy     experiments/triviaqa/unified_new_validation_plotting_400_1000/cheap_crag_unified_alpha010.json \
  --exp_policy       experiments/triviaqa/unified_new_validation_plotting_400_1000/exp_crag_unified_alpha010.json \
  --corpus           data/corpus/triviaqa_corpus.txt \
  --triviaqa_jsonl   data/raw/triviaqa_cal_1000_3000_1.jsonl \
  --out_jsonl        experiments/triviaqa/unified_new_validation_plotting_400_1000/batch_unified_outputs_1000_3000_1.jsonl \
  --cheap_model      distilgpt2 \
  --exp_model        microsoft/phi-2 \
  --cheap_provider   openai \
  --exp_provider     openai \
  --cheap_openai_model gpt-4o-mini \
  --exp_openai_model   gpt-4.1-mini \
  --num_samples      3 \
  --temperature      0.9 \
  --top_p            0.9 \
  --max_new_tokens   32 \
  --max_examples     2000 \
  --telemetry_path   experiments/triviaqa/logs/telemetry_batch.jsonl
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional
import json

from ur_rag.offline import load_unified_policy
from ur_rag.online import CRAGUnifiedController
from ur_rag.rag_backend import RAGBackend, RAGBackendConfig
from ur_rag.telemetry import TelemetryWriter, measure_call


def load_corpus(path: str) -> List[str]:
    return [l.strip() for l in open(path, "r", encoding="utf-8") if l.strip()]


def load_triviaqa(path: str, max_examples: Optional[int] = None) -> List[Dict[str, Any]]:
    data: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if max_examples is not None and i >= max_examples:
                break
            ex = json.loads(line)
            data.append(ex)
    return data


def build_backend(
    corpus_path: str,
    provider: str,
    model_name: str,
    openai_model: Optional[str],
    num_samples: int,
    temperature: float,
    top_p: float,
    max_new_tokens: int,
    top_k_docs: int = 5,
    max_context_chars: int = 4000,
    lucene_cache_dir: str = "data/corpus",
    lucene_threads: int = 4,
) -> RAGBackend:
    from ur_rag.lucene_bm25 import LuceneBM25Retriever

    corpus = load_corpus(corpus_path)
    corpus_tag = Path(corpus_path).stem
    retriever = LuceneBM25Retriever(
        corpus_texts=corpus,
        index_dir=os.path.join(lucene_cache_dir, f"lucene_bm25_index.{corpus_tag}"),
        k1=1.2,
        b=0.75,
        threads=lucene_threads,
    )
    cfg = RAGBackendConfig(
        model_name=model_name,
        provider=provider,               # type: ignore[arg-type]
        openai_model=openai_model,
        num_samples=num_samples,
        temperature=temperature,
        top_p=top_p,
        max_new_tokens=max_new_tokens,
        top_k_docs=top_k_docs,
        max_context_chars=max_context_chars,
    )
    return RAGBackend(cfg, retriever)


def ragres_to_telemetry_blob(r: Any) -> Optional[Dict[str, Any]]:
    if r is None:
        return None
    return {
        "retrieval_score": getattr(r, "retrieval_score", None),
        "semantic_entropy": getattr(r, "semantic_entropy", None),
        "timings": getattr(r, "timings", None),
        "meta": getattr(r, "meta", None),
        "n_docs": len(getattr(r, "documents", []) or []),
        "n_samples": len(getattr(r, "samples", []) or []),
    }


def main() -> None:
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--cheap_policy", required=True)
    p.add_argument("--exp_policy", required=True)
    p.add_argument("--corpus", required=True)
    p.add_argument("--triviaqa_jsonl", required=True)
    p.add_argument("--out_jsonl", required=True)
    p.add_argument("--max_examples", type=int, default=1000)

    # Optional telemetry
    p.add_argument(
        "--telemetry_path",
        type=str,
        default=None,
        help="If set, append JSONL telemetry for each question to this path.",
    )

    # model/provider args
    p.add_argument("--cheap_model", default="distilgpt2")
    p.add_argument("--exp_model", default="microsoft/phi-2")
    p.add_argument("--cheap_provider", choices=["hf", "openai"], default="openai")
    p.add_argument("--exp_provider", choices=["hf", "openai"], default="openai")
    p.add_argument("--cheap_openai_model", default="gpt-4o-mini")
    p.add_argument("--exp_openai_model", default="gpt-4.1-mini")

    # shared generation hyperparams
    p.add_argument("--num_samples", type=int, default=3)
    p.add_argument("--temperature", type=float, default=0.9)
    p.add_argument("--top_p", type=float, default=0.9)
    p.add_argument("--max_new_tokens", type=int, default=32)

    # retrieval/context knobs (optional)
    p.add_argument("--top_k_docs", type=int, default=5)
    p.add_argument("--max_context_chars", type=int, default=4000)

    # Lucene BM25 index location (built once per corpus, then reused)
    p.add_argument("--lucene_cache_dir", type=str, default="data/corpus")
    p.add_argument("--lucene_threads", type=int, default=4)

    args = p.parse_args()

    # Build backends
    cheap_backend = build_backend(
        corpus_path=args.corpus,
        provider=args.cheap_provider,
        model_name=args.cheap_model,
        openai_model=args.cheap_openai_model if args.cheap_provider == "openai" else None,
        num_samples=args.num_samples,
        temperature=args.temperature,
        top_p=args.top_p,
        max_new_tokens=args.max_new_tokens,
        top_k_docs=args.top_k_docs,
        max_context_chars=args.max_context_chars,
        lucene_cache_dir=args.lucene_cache_dir,
        lucene_threads=args.lucene_threads,
    )
    exp_backend = build_backend(
        corpus_path=args.corpus,
        provider=args.exp_provider,
        model_name=args.exp_model,
        openai_model=args.exp_openai_model if args.exp_provider == "openai" else None,
        num_samples=args.num_samples,
        temperature=args.temperature,
        top_p=args.top_p,
        max_new_tokens=args.max_new_tokens,
        top_k_docs=args.top_k_docs,
        max_context_chars=args.max_context_chars,
        lucene_cache_dir=args.lucene_cache_dir,
        lucene_threads=args.lucene_threads,
    )

    cheap_pol = load_unified_policy(args.cheap_policy)
    exp_pol = load_unified_policy(args.exp_policy)
    controller = CRAGUnifiedController(
        cheap_policy=cheap_pol,
        exp_policy=exp_pol,
        cheap_backend=cheap_backend,
        expensive_backend=exp_backend,
    )

    data = load_triviaqa(args.triviaqa_jsonl, max_examples=args.max_examples)

    out_path = Path(args.out_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_f = out_path.open("w", encoding="utf-8")

    writer = TelemetryWriter(args.telemetry_path) if args.telemetry_path else None

    for ex in data:
        q = ex["question"]
        ex_id = ex.get("id")

        if writer is not None:
            # measure controller end-to-end
            result, rec = measure_call(
                tier="controller",
                query=q,
                fn=lambda: controller.infer(q),
            )

            raw = result.get("raw") or {}
            cheap_raw = raw.get("cheap")
            exp_raw = raw.get("expensive")

            rec.extra = {
                "source": "batch_infer_triviaqa",
                "id": ex_id,
                "tier_decision": result.get("tier"),
                "escalated": result.get("escalated"),
                "final_retrieval_score": result.get("retrieval_score"),
                "final_semantic_entropy": result.get("semantic_entropy"),
                "cheap": ragres_to_telemetry_blob(cheap_raw),
                "expensive": ragres_to_telemetry_blob(exp_raw),
            }
            writer.write(rec)
        else:
            result = controller.infer(q)

        out = {
            "id": ex_id,
            "question": q,
            "gold_answers": ex.get("answers"),
            "tier": result.get("tier"),
            "retrieval_score": result.get("retrieval_score"),
            "semantic_entropy": result.get("semantic_entropy"),
            "answer": result.get("answer"),
        }

        # Safe optional additions (won't break older eval scripts)
        if isinstance(result, dict):
            out["escalated"] = result.get("escalated", None)

        out_f.write(json.dumps(out) + "\n")

    out_f.close()


if __name__ == "__main__":
    main()
