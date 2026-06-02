#!/usr/bin/env python
"""
Run UR-RAG / unified inference against a saved experiment policy.

This wrapper is intended to mirror the offline experiment setup more closely
than scripts/online/inference_entrypoint.py:
  - auto-loads cheap/exp unified policies from an experiment directory
  - supports the same retriever families used offline
  - supports either a single query or a REPL

Examples
--------
TriviaQA DPR, HF->OpenAI (M1+R2)
python scripts/online/unified_infer_experiment.py \
  --experiment_dir experiments/triviaqa/unified_rag_20260208-014948_seed0_a0.20_lr1.0_ls1.0_q0.8.DPR_cluster_hfopenai_dpr_03072026_1 \
  --corpus data/corpus/triviaqa_evidence.txt \
  --retriever_kind dpr \
  --stack hf_openai \
  --pretty \
  "Who wrote The Old Man and the Sea?"


python3 scripts/online/unified_infer_experiment.py \
    --experiment_dir experiments/triviaqa/unified_rag_20260208-014948_seed0_a0.20_lr1.0_ls1.0_q0.8.DPR_cluster_hfopenai_dpr_03072026_1 \
    --corpus data/corpus/triviaqa_evidence.txt \
    --retriever_kind dpr \
    --stack hf_openai \
    --enable_support \
    --pretty \
    "Who wrote The Old Man and the Sea?"


TriviaQA BM25 Lucene, OpenAI->OpenAI (M2+R1)
python scripts/online/unified_infer_experiment.py \
  --experiment_dir experiments/triviaqa/unified_rag_20260216-004804_seed0_a0.20_lr1.0_ls1.0_q0.8.bm25lucene_cluster_openaiopenai_lucene_03152026_1 \
  --corpus data/corpus/triviaqa_evidence.txt \
  --retriever_kind bm25_lucene \
  --stack openai_openai \
  --pretty \
  "What is the capital of France?"


M1+R2: DPR, HF->OpenAI

  python3 scripts/online/unified_infer_experiment.py \
    --experiment_dir experiments/triviaqa/unified_rag_20260208-014948_seed0_a0.20_lr1.0_ls1.0_q0.8.DPR_cluster_hfopenai_dpr_03072026_1 \
    --corpus data/corpus/triviaqa_evidence.txt \
    --retriever_kind dpr \
    --stack hf_openai \
    --enable_support \
    --pretty \
    "Your question here"

  M2+R2: DPR, OpenAI->OpenAI

  python3 scripts/online/unified_infer_experiment.py \
    --experiment_dir experiments/triviaqa/unified_rag_20260215-073052_seed0_a0.20_lr1.0_ls1.0_q0.8.DPR_cluster_openaiopenai_dpr_03152026_1
  \
    --corpus data/corpus/triviaqa_evidence.txt \
    --retriever_kind dpr \
    --stack openai_openai \
    --enable_support \
    --pretty \
    "Your question here"

  M2+R1: BM25 Lucene, OpenAI->OpenAI

  python3 scripts/online/unified_infer_experiment.py \
    --experiment_dir experiments/triviaqa/unified_rag_20260216-
  004804_seed0_a0.20_lr1.0_ls1.0_q0.8.bm25lucene_cluster_openaiopenai_lucene_03152026_1 \
    --corpus data/corpus/triviaqa_evidence.txt \
    --retriever_kind bm25_lucene \
    --stack openai_openai \
    --enable_support \
    --pretty \
    "Your question here"

  M1+R1: BM25 Lucene, HF->OpenAI

  python3 scripts/online/unified_infer_experiment.py \
    --experiment_dir experiments/triviaqa/unified_rag_20260225-
  002617_seed0_a0.20_lr1.0_ls1.0_q0.8.bm25lucene_cluster_hfopenai_lucene_03252026_1 \
    --corpus data/corpus/triviaqa_evidence.txt \
    --retriever_kind bm25_lucene \
    --stack hf_openai \
    --enable_support \
    --pretty \
    "Your question here"

  If you want REPL mode, replace the final question with --repl.

  Example:

  python3 scripts/online/unified_infer_experiment.py \
    --experiment_dir experiments/triviaqa/unified_rag_20260215-073052_seed0_a0.20_lr1.0_ls1.0_q0.8.DPR_cluster_openaiopenai_dpr_03152026_1
  \
    --corpus data/corpus/triviaqa_evidence.txt \
    --retriever_kind dpr \
    --stack openai_openai \
    --enable_support \
    --repl



"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from ur_rag.dense_adapters import make_dpr_retriever_from_corpus
from ur_rag.offline import load_unified_policy
from ur_rag.online import CRAGUnifiedController
from ur_rag.rag_backend import RAGBackend, RAGBackendConfig
from ur_rag.rag_types import Document, RAGResult
from ur_rag.retriever import Retriever
from ur_rag.telemetry import TelemetryWriter, measure_call
from ur_rag.verifier import EntailmentVerifier, EvidenceSupportScorer


def _default_serializer(obj: Any) -> Any:
    if isinstance(obj, Document):
        return {"id": obj.id, "text": obj.text, "score": obj.score}
    if isinstance(obj, RAGResult):
        return {
            "answer": obj.answer,
            "retrieval_score": obj.retrieval_score,
            "semantic_entropy": obj.semantic_entropy,
            "meta": obj.meta,
            "n_docs": len(obj.documents or []),
        }
    return repr(obj)


def _ragres_to_telemetry_blob(r: Any) -> Optional[Dict[str, Any]]:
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


def _load_corpus(path: str) -> List[str]:
    with open(path, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def _resolve_policy_path(experiment_dir: str, explicit: Optional[str], filename: str) -> str:
    if explicit:
        return explicit
    candidate = os.path.join(experiment_dir, filename)
    if not os.path.exists(candidate):
        raise FileNotFoundError(f"Missing policy file: {candidate}")
    return candidate


def _build_retriever(args: argparse.Namespace) -> Retriever:
    if args.retriever_kind == "bm25_lucene":
        from ur_rag.lucene_bm25 import LuceneBM25Retriever

        corpus_texts = _load_corpus(args.corpus)
        corpus_tag = Path(args.corpus).stem
        return LuceneBM25Retriever(
            corpus_texts=corpus_texts,
            index_dir=os.path.join(args.dense_cache_dir, f"lucene_bm25_index.{corpus_tag}"),
            k1=1.2,
            b=0.75,
            threads=args.lucene_threads,
        )

    return make_dpr_retriever_from_corpus(
        args.corpus,
        cache_dir=args.dense_cache_dir,
        batch_size=args.dense_batch_size,
        shard_size=args.dense_shard_size,
        search_batch_docs=args.dense_search_batch_docs,
        store_dtype=args.dense_store_dtype,
        search_device=args.dense_search_device,
    )


def _stack_defaults(stack: str) -> Dict[str, Dict[str, Optional[str]]]:
    if stack == "hf_openai":
        return {
            "cheap": {
                "provider": "hf",
                "model_name": "mistralai/Mistral-7B-Instruct-v0.3",
                "openai_model": None,
            },
            "exp": {
                "provider": "openai",
                "model_name": "unused",
                "openai_model": "gpt-4.1-mini",
            },
        }
    return {
        "cheap": {
            "provider": "openai",
            "model_name": "unused",
            "openai_model": "gpt-4o-mini",
        },
        "exp": {
            "provider": "openai",
            "model_name": "unused",
            "openai_model": "gpt-4.1-mini",
        },
    }


def _make_backend(
    retriever: Retriever,
    *,
    provider: str,
    model_name: str,
    openai_model: Optional[str],
    num_samples: int,
    temperature: float,
    top_p: float,
    max_new_tokens: int,
    top_k_docs: int,
    max_context_chars: int,
) -> RAGBackend:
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
    p = argparse.ArgumentParser(description="Run unified UR-RAG inference from a saved experiment directory.")
    p.add_argument("--experiment_dir", required=True, help="Directory containing cheap_crag_unified.json and exp_crag_unified.json")
    p.add_argument("--cheap_policy", default=None, help="Optional explicit cheap unified policy path")
    p.add_argument("--exp_policy", default=None, help="Optional explicit expensive unified policy path")
    p.add_argument("--corpus", required=True, help="One-passage-per-line corpus text file used by the retriever")
    p.add_argument(
        "--retriever_kind",
        default="bm25_lucene",
        choices=["bm25_lucene", "dpr"],
        help="Retriever backend to use online. Match this to the experiment family you want to test.",
    )
    p.add_argument(
        "--stack",
        default="openai_openai",
        choices=["hf_openai", "openai_openai"],
        help="Paper model stack preset. Override with per-tier provider/model flags if needed.",
    )

    p.add_argument("--cheap_provider", choices=["hf", "openai"], default=None)
    p.add_argument("--exp_provider", choices=["hf", "openai"], default=None)
    p.add_argument("--cheap_model", default=None)
    p.add_argument("--exp_model", default=None)
    p.add_argument("--cheap_openai_model", default=None)
    p.add_argument("--exp_openai_model", default=None)

    p.add_argument("--cheap_num_samples", type=int, default=8)
    p.add_argument("--exp_num_samples", type=int, default=8)
    p.add_argument("--cheap_temperature", type=float, default=0.7)
    p.add_argument("--exp_temperature", type=float, default=0.7)
    p.add_argument("--cheap_top_p", type=float, default=0.95)
    p.add_argument("--exp_top_p", type=float, default=0.95)
    p.add_argument("--cheap_max_new_tokens", type=int, default=64)
    p.add_argument("--exp_max_new_tokens", type=int, default=64)
    p.add_argument("--top_k_docs", type=int, default=10)
    p.add_argument("--max_context_chars", type=int, default=4000)

    p.add_argument("--dense_cache_dir", default="data/corpus")
    p.add_argument("--dense_batch_size", type=int, default=16)
    p.add_argument("--dense_store_dtype", default="fp32", choices=["fp32", "fp16"])
    p.add_argument("--dense_shard_size", type=int, default=100000)
    p.add_argument("--dense_search_batch_docs", type=int, default=50000)
    p.add_argument("--dense_search_device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    p.add_argument("--lucene_threads", type=int, default=4)

    p.add_argument("--enable_support", action="store_true", help="Enable pred_answer_support via the entailment scorer")
    p.add_argument("--entailment_mode", choices=["hf", "openai"], default="hf")
    p.add_argument("--entailment_hf_model", default="microsoft/deberta-v2-xlarge-mnli")
    p.add_argument("--entailment_openai_model", default="gpt-4o-mini")

    p.add_argument("--pretty", action="store_true")
    p.add_argument("--json", action="store_true")
    p.add_argument("--repl", action="store_true")
    p.add_argument("--telemetry_path", default=None)
    p.add_argument("query", nargs="?", default=None)

    args = p.parse_args()

    if not args.query and not args.repl:
        print("Error: provide a query or use --repl", file=sys.stderr)
        sys.exit(2)

    defaults = _stack_defaults(args.stack)
    cheap_provider = args.cheap_provider or defaults["cheap"]["provider"]
    exp_provider = args.exp_provider or defaults["exp"]["provider"]
    cheap_model = args.cheap_model or defaults["cheap"]["model_name"] or "distilgpt2"
    exp_model = args.exp_model or defaults["exp"]["model_name"] or "gpt2"
    cheap_openai_model = args.cheap_openai_model or defaults["cheap"]["openai_model"]
    exp_openai_model = args.exp_openai_model or defaults["exp"]["openai_model"]

    cheap_policy_path = _resolve_policy_path(args.experiment_dir, args.cheap_policy, "cheap_crag_unified.json")
    exp_policy_path = _resolve_policy_path(args.experiment_dir, args.exp_policy, "exp_crag_unified.json")

    retriever = _build_retriever(args)
    cheap_backend = _make_backend(
        retriever,
        provider=cheap_provider,
        model_name=cheap_model,
        openai_model=cheap_openai_model,
        num_samples=args.cheap_num_samples,
        temperature=args.cheap_temperature,
        top_p=args.cheap_top_p,
        max_new_tokens=args.cheap_max_new_tokens,
        top_k_docs=args.top_k_docs,
        max_context_chars=args.max_context_chars,
    )
    exp_backend = _make_backend(
        retriever,
        provider=exp_provider,
        model_name=exp_model,
        openai_model=exp_openai_model,
        num_samples=args.exp_num_samples,
        temperature=args.exp_temperature,
        top_p=args.exp_top_p,
        max_new_tokens=args.exp_max_new_tokens,
        top_k_docs=args.top_k_docs,
        max_context_chars=args.max_context_chars,
    )

    support_scorer = None
    if args.enable_support:
        ent = EntailmentVerifier(
            mode=args.entailment_mode,
            hf_model_name=args.entailment_hf_model,
            openai_model=args.entailment_openai_model,
        )
        support_scorer = EvidenceSupportScorer(ent)

    controller = CRAGUnifiedController(
        cheap_policy=load_unified_policy(cheap_policy_path),
        exp_policy=load_unified_policy(exp_policy_path),
        cheap_backend=cheap_backend,
        expensive_backend=exp_backend,
        support_scorer=support_scorer,
    )

    writer = TelemetryWriter(args.telemetry_path) if args.telemetry_path else None

    def run_once(query: str) -> Dict[str, Any]:
        if writer is None:
            return controller.infer(query)
        result, rec = measure_call(tier="controller", query=query, fn=lambda: controller.infer(query))
        raw = result.get("raw") or {}
        rec.extra = {
            "policy": "unified",
            "experiment_dir": args.experiment_dir,
            "retriever_kind": args.retriever_kind,
            "tier_decision": result.get("tier"),
            "escalated": result.get("escalated"),
            "scores": result.get("scores") or {},
            "cheap": _ragres_to_telemetry_blob(raw.get("cheap")),
            "expensive": _ragres_to_telemetry_blob(raw.get("expensive")),
            "warnings": (result.get("debug") or {}).get("warnings", []),
        }
        writer.write(rec)
        return result

    def emit(result: Dict[str, Any]) -> None:
        if args.pretty or args.json:
            if args.pretty:
                print(json.dumps(result, indent=2, default=_default_serializer))
            else:
                print(json.dumps(result, default=_default_serializer))
            return

        scores = result.get("scores") or {}
        tier = result.get("tier")
        escalated = bool(result.get("escalated"))
        print(f"gate decision: tier={tier} escalated={escalated}")
        if scores.get("retrieval_score") is not None:
            print(f"retrieval_score={float(scores['retrieval_score']):.4f}")
        if scores.get("semantic_entropy") is not None:
            print(f"semantic_entropy={float(scores['semantic_entropy']):.4f}")
        if scores.get("p_max_cluster") is not None:
            print(f"p_max_cluster={float(scores['p_max_cluster']):.4f}")
        if scores.get("pred_answer_support") is not None:
            print(f"pred_answer_support={float(scores['pred_answer_support']):.4f}")
        if scores.get("unified_risk") is not None:
            print(f"unified_risk={float(scores['unified_risk']):.4f}")

        warns = (result.get("debug") or {}).get("warnings") or []
        if warns:
            print("\nwarnings:")
            for w in warns:
                print(f"- {w}")

        print("\nanswer:\n" + str(result.get("answer")))
        docs = result.get("documents") or []
        if docs:
            print("\ndocuments:")
            for i, doc in enumerate(docs, start=1):
                score = getattr(doc, "score", None)
                text = getattr(doc, "text", "")
                preview = " ".join(str(text).split())[:260]
                print(f"{i}. score={score} {preview}")

    if args.repl:
        print("UR-RAG interactive mode. Type a question; 'exit' to quit.\n")
        while True:
            try:
                q = input("> ").strip()
            except EOFError:
                break
            if not q:
                continue
            if q.lower() in {"exit", "quit"}:
                break
            emit(run_once(q))
            print()
        return

    emit(run_once(args.query))


if __name__ == "__main__":
    main()
