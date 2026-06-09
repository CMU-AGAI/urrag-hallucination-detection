#!/usr/bin/env python

"""
Online inference entrypoint for CRC+SE multi-tier RAG.

Single-query CLI that loads a calibrated UR-RAG policy, builds the bundled
Lucene BM25 + HF/OpenAI two-tier RAG stack, and runs one inference (with
optional telemetry logging). Use this for paper reproduction or quick sanity
checks. For deployment over your own RAG service, use the package-level CLI
(`ur_rag --cheap_backend ...`); see `examples/my_backend.py`.

Requires Pyserini for the Lucene BM25 retriever (matches Eq. 1 of the paper).

## Unified mode (recommended; matches the paper's controller)

    python scripts/online/inference_entrypoint.py \\
        --mode crag_unified \\
        --cheap_policy experiments/<run>/cheap_crag_unified.json \\
        --exp_policy   experiments/<run>/exp_crag_unified.json \\
        --corpus       data/corpus/my_corpus.txt \\
        "What is the capital of France?"

## Decomposed CRC+SE mode (legacy two-stage thresholds)

    python scripts/online/inference_entrypoint.py \\
        --mode crc_se \\
        --cheap_policy experiments/<run>/cheap_policy.json \\
        --exp_policy   experiments/<run>/exp_policy.json \\
        --corpus       data/corpus/my_corpus.txt \\
        "..."

## OpenAI for cheap/exp generation tiers

    export OPENAI_API_KEY="<your-key>"
    python scripts/online/inference_entrypoint.py \\
        --mode crag_unified \\
        --cheap_policy experiments/<run>/cheap_crag_unified.json \\
        --exp_policy   experiments/<run>/exp_crag_unified.json \\
        --corpus       data/corpus/my_corpus.txt \\
        --cheap_provider openai --cheap_openai_model gpt-4o-mini \\
        --exp_provider   openai --exp_openai_model   gpt-4.1-mini \\
        "..."
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import List, Optional, Any, Dict

from ur_rag.offline import load_policy, load_unified_policy
from ur_rag.online import CRCSEController, CRAGUnifiedController
from ur_rag.rag_backend import RAGBackend, RAGBackendConfig
from ur_rag.rag_types import Document
from ur_rag.telemetry import TelemetryWriter, measure_call


from ur_rag.verifier import EntailmentVerifier, EvidenceSupportScorer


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


def load_corpus(path: str) -> List[str]:
    texts: List[str] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            t = line.strip()
            if t:
                texts.append(t)
    return texts


def build_backend(
    corpus_path: str,
    provider: str,
    model_name: str,
    openai_model: Optional[str] = None,
    num_samples: int = 4,
    temperature: float = 0.8,
    top_p: float = 0.95,
    max_new_tokens: int = 64,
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
        provider=provider,  # type: ignore[arg-type]
        openai_model=openai_model,
        num_samples=num_samples,
        temperature=temperature,
        top_p=top_p,
        max_new_tokens=max_new_tokens,
        top_k_docs=top_k_docs,
        max_context_chars=max_context_chars,
    )
    return RAGBackend(cfg, retriever)


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument("--cheap_policy", type=str, required=True)
    parser.add_argument("--exp_policy", type=str, required=True)

    parser.add_argument("--corpus", type=str, required=True)

    parser.add_argument("--cheap_model", type=str, default="distilgpt2")
    parser.add_argument("--exp_model", type=str, default="gpt2")

    parser.add_argument("--pretty", action="store_true")
    parser.add_argument("query", type=str)

    parser.add_argument("--telemetry_path", type=str, default=None)

    parser.add_argument("--cheap_provider", type=str, choices=["hf", "openai"], default="hf")
    parser.add_argument("--exp_provider", type=str, choices=["hf", "openai"], default="hf")
    parser.add_argument("--cheap_openai_model", type=str, default=None)
    parser.add_argument("--exp_openai_model", type=str, default=None)

    parser.add_argument(
        "--mode",
        type=str,
        default="crc_se",
        choices=["crc_se", "crag_unified"],
        help="crc_se (two-stage CRC) or crag_unified (unified retrieval+SE).",
    )

    # Cheap tier generation hyperparameters
    parser.add_argument("--cheap_num_samples", type=int, default=4)
    parser.add_argument("--cheap_temperature", type=float, default=0.7)
    parser.add_argument("--cheap_top_p", type=float, default=0.95)
    parser.add_argument("--cheap_max_new_tokens", type=int, default=64)

    # Expensive tier generation hyperparameters
    parser.add_argument("--exp_num_samples", type=int, default=4)
    parser.add_argument("--exp_temperature", type=float, default=0.7)
    parser.add_argument("--exp_top_p", type=float, default=0.95)
    parser.add_argument("--exp_max_new_tokens", type=int, default=64)

    # Retrieval/context knobs (shared)
    parser.add_argument("--top_k_docs", type=int, default=3)
    parser.add_argument("--max_context_chars", type=int, default=4000)

    # Lucene BM25 index location (built once per corpus, then reused)
    parser.add_argument("--lucene_cache_dir", type=str, default="data/corpus")
    parser.add_argument("--lucene_threads", type=int, default=4)

    # NEW: entailment/support scorer for unified inference
    parser.add_argument("--entailment_mode", type=str, choices=["hf", "openai"], default="hf")
    parser.add_argument("--entailment_hf_model", type=str, default="microsoft/deberta-v2-xlarge-mnli")
    parser.add_argument("--entailment_openai_model", type=str, default="gpt-4o-mini")

    args = parser.parse_args()

    # --- Build backends ---
    cheap_backend = build_backend(
        corpus_path=args.corpus,
        provider=args.cheap_provider,
        model_name=args.cheap_model,
        openai_model=args.cheap_openai_model,
        num_samples=args.cheap_num_samples,
        temperature=args.cheap_temperature,
        top_p=args.cheap_top_p,
        max_new_tokens=args.cheap_max_new_tokens,
        top_k_docs=args.top_k_docs,
        max_context_chars=args.max_context_chars,
        lucene_cache_dir=args.lucene_cache_dir,
        lucene_threads=args.lucene_threads,
    )
    exp_backend = build_backend(
        corpus_path=args.corpus,
        provider=args.exp_provider,
        model_name=args.exp_model,
        openai_model=args.exp_openai_model,
        num_samples=args.exp_num_samples,
        temperature=args.exp_temperature,
        top_p=args.exp_top_p,
        max_new_tokens=args.exp_max_new_tokens,
        top_k_docs=args.top_k_docs,
        max_context_chars=args.max_context_chars,
        lucene_cache_dir=args.lucene_cache_dir,
        lucene_threads=args.lucene_threads,
    )

    # --- Build controller according to mode ---
    if args.mode == "crc_se":
        cheap_thresholds = load_policy(args.cheap_policy)
        exp_thresholds = load_policy(args.exp_policy)
        controller = CRCSEController(
            cheap_thresholds=cheap_thresholds,
            exp_thresholds=exp_thresholds,
            cheap_backend=cheap_backend,
            expensive_backend=exp_backend,
        )

    elif args.mode == "crag_unified":
        cheap_pol = load_unified_policy(args.cheap_policy)
        exp_pol = load_unified_policy(args.exp_policy)

        # NEW: support scorer used by CRAGUnifiedController to compute pred_answer_support online
        ent_verifier = EntailmentVerifier(
            mode=args.entailment_mode,
            hf_model_name=args.entailment_hf_model,
            openai_model=args.entailment_openai_model,
        )
        support_scorer = EvidenceSupportScorer(ent_verifier)

        controller = CRAGUnifiedController(
            cheap_policy=cheap_pol,
            exp_policy=exp_pol,
            cheap_backend=cheap_backend,
            expensive_backend=exp_backend,
            support_scorer=support_scorer,
        )
    else:
        raise ValueError(f"Unknown mode: {args.mode}")

    writer = TelemetryWriter(args.telemetry_path) if args.telemetry_path else None

    if writer is not None:
        result, rec = measure_call(
            tier="controller",
            query=args.query,
            fn=lambda: controller.infer(args.query),
        )

        raw = result.get("raw") or {}
        cheap_raw = raw.get("cheap")
        exp_raw = raw.get("expensive")
        scores = result.get("scores") or {}

        rec.extra = {
            "mode": args.mode,
            "tier_decision": result.get("tier"),
            "escalated": result.get("escalated"),
            "final_retrieval_score": scores.get("retrieval_score"),
            "final_semantic_entropy": scores.get("semantic_entropy"),
            "final_unified_risk": scores.get("unified_risk"),
            "cheap": ragres_to_telemetry_blob(cheap_raw),
            "expensive": ragres_to_telemetry_blob(exp_raw),
        }

        writer.write(rec)
    else:
        result = controller.infer(args.query)

    def default_serializer(obj):
        if isinstance(obj, Document):
            return {"id": obj.id, "text": obj.text, "score": obj.score}
        return repr(obj)

    if args.pretty:
        print(json.dumps(result, indent=2, default=default_serializer))
    else:
        scores = result.get("scores") or {}
        r = scores.get("retrieval_score")
        s = scores.get("semantic_entropy")
        print(f"Tier: {result['tier']}")
        print(f"Retrieval score: {r:.4f}" if isinstance(r, float) else f"Retrieval score: {r}")
        print(f"Semantic entropy: {s:.4f}" if isinstance(s, float) else f"Semantic entropy: {s}")
        print("Answer:")
        print(result.get("answer") if result.get("answer") is not None else "[abstain]")
        print("\nTop documents:")
        for d in result.get("documents") or []:
            print(f"- ({d.score:.3f}) {d.text}")


if __name__ == "__main__":  # pragma: no cover
    main()
