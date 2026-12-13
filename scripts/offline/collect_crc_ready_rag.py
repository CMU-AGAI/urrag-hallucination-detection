#!/usr/bin/env python
"""
Collect CRC-ready examples from a RAG system for calibration/evaluation.

Key property for research:
- Deterministic randomization: given --seed, we produce a stable random order
  AND (optionally) a stable subset when --max_examples > 0.
- Resume-safe: same order is reconstructed every run, then we skip already-done IDs.

This prevents "weird" changes after adding randomness.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import random
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch
from tqdm import tqdm

from ur_rag.logger import init_run_logger
from ur_rag.rag_backend import RAGBackend, RAGBackendConfig
from ur_rag.rag_types import Document
from ur_rag.verifier import EntailmentVerifier, EvidenceSupportScorer
from ur_rag.telemetry import TelemetryWriter, measure_call
from ur_rag.dense_adapters import (
    make_dpr_retriever_from_corpus,
)

logger, RUN_DIR = init_run_logger("collect_crc_ready_rag")


# ------------------------- Types -------------------------


@dataclass
class QAExample:
    id: str
    question: str
    answers: List[str]


# ------------------------- Checkpointing -------------------------


def atomic_pickle_dump(path: str, obj: Any) -> None:
    tmp = path + ".tmp"
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(tmp, "wb") as f:
        pickle.dump(obj, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)  # atomic on POSIX


def maybe_checkpoint(rows: List[Dict[str, Any]], ckpt_path: str, every_n: int) -> None:
    if not ckpt_path:
        return
    n = len(rows)
    if n == 0:
        return
    if every_n > 0 and (n % every_n == 0):
        atomic_pickle_dump(ckpt_path, rows)
        logger.info("[collect_crc_ready_rag] checkpointed %d rows -> %s", n, ckpt_path)


# ------------------------- Helpers -------------------------


def _dedupe_keep_order(xs: List[str]) -> List[str]:
    out: List[str] = []
    seen = set()
    for x in xs:
        x = str(x).strip()
        if not x or x in seen:
            continue
        seen.add(x)
        out.append(x)
    return out


def load_qa_jsonl(path: str, q_field: str, a_field: str, id_field: str) -> List[QAExample]:
    examples: List[QAExample] = []
    with open(path, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if not line.strip():
                continue
            obj = json.loads(line)

            q = str(obj.get(q_field, "")).strip()
            primary = obj.get(a_field, "")
            if isinstance(primary, (list, tuple)) and primary:
                primary = primary[0]
            primary = str(primary).strip()

            aliases = obj.get("aliases", [])
            if not isinstance(aliases, list):
                aliases = []

            answers: List[str] = []
            if primary:
                answers.append(primary)
            answers.extend(str(a) for a in aliases)
            answers = _dedupe_keep_order(answers)

            ex_id = str(obj.get(id_field, idx))
            examples.append(QAExample(id=ex_id, question=q, answers=answers))
    return examples


def load_corpus(path: str) -> List[str]:
    texts: List[str] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            t = line.strip()
            if t:
                texts.append(t)
    return texts


def normalize_text(t: str) -> str:
    t = (t or "").lower().strip()
    t = re.sub(r"[^a-z0-9\s]", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def token_f1(a: str, b: str) -> float:
    A = normalize_text(a).split()
    B = normalize_text(b).split()
    if not A or not B:
        return 0.0
    ca, cb = Counter(A), Counter(B)
    overlap = sum((ca & cb).values())
    prec = overlap / max(1, len(B))
    rec = overlap / max(1, len(A))
    return 0.0 if (prec + rec) == 0 else (2 * prec * rec / (prec + rec))


def best_doc_overlap_f1_with_argmax(aliases: List[str], docs: List[Document]) -> Tuple[float, int, str]:
    if not aliases or not docs:
        return 0.0, -1, ""
    best, best_i, best_a = 0.0, -1, ""
    for a in aliases:
        a = (a or "").strip()
        if not a:
            continue
        for i, d in enumerate(docs):
            v = token_f1(a, d.text)
            if v > best:
                best, best_i, best_a = v, i, a
    return best, best_i, best_a


def best_doc_rouge_recall_with_argmax(
    aliases: List[str], docs: List[Document], rouge
) -> Tuple[float, int, str]:
    if not aliases or not docs:
        return 0.0, -1, ""
    best, best_i, best_a = 0.0, -1, ""
    for a in aliases:
        a = (a or "").strip()
        if not a:
            continue
        for i, d in enumerate(docs):
            txt = (d.text or "").strip()
            if not txt:
                continue
            v = float(rouge.score(a, txt)["rougeL"].recall)
            if v > best:
                best, best_i, best_a = v, i, a
    return best, best_i, best_a


def best_answer_match_f1(gold_answers: List[str], pred_answer: str) -> float:
    best = 0.0
    for ga in gold_answers:
        best = max(best, token_f1(ga, pred_answer))
    return best


def is_refusal_text(answer: str) -> int:
    a = normalize_text(answer)
    if not a:
        return 1
    patterns = [
        "i dont know",
        "i do not know",
        "cannot answer",
        "can't answer",
        "not enough information",
        "insufficient information",
        "i am not sure",
        "unsure",
        "no information",
    ]
    return 1 if any(p in a for p in patterns) else 0


def _get_meta(result: Any) -> Dict[str, Any]:
    m = getattr(result, "meta", None)
    return m if isinstance(m, dict) else {}


def _safe_float(x: Any, default: float = float("nan")) -> float:
    try:
        if x is None:
            return default
        v = float(x)
        if not math.isfinite(v):
            return default
        return v
    except Exception:
        return default


def _safe_int(x: Any, default: int = 0) -> int:
    try:
        if x is None:
            return default
        return int(x)
    except Exception:
        return default


def serialize_docs(docs: List[Document], max_chars: int = 2500) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for i, d in enumerate(docs):
        txt = (getattr(d, "text", "") or "")
        out.append(
            {
                "rank": i,
                "doc_id": getattr(d, "id", None) or getattr(d, "doc_id", None),
                "title": getattr(d, "title", None),
                "source": getattr(d, "source", None) or getattr(d, "url", None),
                "score": getattr(d, "score", None),
                "text": txt,
            }
        )
    return out


def compute_labels(
    gold_answers: List[str],
    pred_answer: Optional[str],
    docs: List[Document],
    support_scorer: EvidenceSupportScorer,
    *,
    support_threshold: float = 0.5,
    f1_evidence_threshold: float = 0.35,
    rouge_threshold: float = 0.30,
    correct_f1_threshold: float = 0.5,
    max_aliases_for_support: int = 8,
) -> Dict[str, Any]:
    pred = pred_answer or ""
    pred_norm = normalize_text(pred)

    if not gold_answers:
        return {
            "fail_ret": -1,
            "fail_gen": 0,
            "is_correct": 0,
            "entail_score": float("nan"),
            "rougeL_recall": 0.0,
            "support_score": 0.0,
            "evidence_f1": 0.0,
            "answer_f1": 0.0,
            "retrieval_label_reason": "unlabeled_no_gold",
            "best_doc_idx": -1,
            "best_alias": "",
        }

    aliases = gold_answers[:max_aliases_for_support]

    evidence_f1, f1_doc_idx, f1_alias = best_doc_overlap_f1_with_argmax(aliases, docs)
    best_rouge, rouge_doc_idx, rouge_alias = best_doc_rouge_recall_with_argmax(
        aliases, docs, support_scorer.rouge
    )

    best_entail = float("nan")
    best_support = 0.0
    best_doc_idx = -1
    best_alias = ""
    path = "lexical"

    if evidence_f1 < f1_evidence_threshold or best_rouge < rouge_threshold:
        path = "entailment"
        best_entail = 0.0
        best_support = 0.0
        for ga in aliases:
            ga = (ga or "").strip()
            if not ga:
                continue
            for i, d in enumerate(docs):
                scores = support_scorer.score_one(d, ga)
                sup = float(scores.get("support", 0.0))
                ent = float(scores.get("entail", 0.0))
                if sup > best_support:
                    best_support = sup
                    best_entail = ent
                    best_doc_idx = i
                    best_alias = ga
            if best_support >= support_threshold:
                break
    else:
        best_support = float(best_rouge)
        if best_rouge >= rouge_threshold:
            best_doc_idx = int(rouge_doc_idx)
            best_alias = str(rouge_alias)
        else:
            best_doc_idx = int(f1_doc_idx)
            best_alias = str(f1_alias)

    retrieval_ok = (
        (math.isfinite(best_support) and best_support >= support_threshold)
        or (evidence_f1 >= f1_evidence_threshold and best_rouge >= rouge_threshold)
    )
    fail_ret = 0 if retrieval_ok else 1

    # final correctness
    is_correct = 0
    best_ans_f1 = 0.0
    for ga in gold_answers:
        ga_norm = normalize_text(ga)
        if ga_norm and ga_norm in pred_norm:
            is_correct = 1
            best_ans_f1 = 1.0
            break
    if is_correct == 0:
        best_ans_f1 = best_answer_match_f1(gold_answers, pred)
        if best_ans_f1 >= correct_f1_threshold:
            is_correct = 1

    fail_gen = 1 if (fail_ret == 0 and is_correct == 0) else 0

    return {
        "fail_ret": int(fail_ret),
        "fail_gen": int(fail_gen),
        "is_correct": int(is_correct),
        "entail_score": float(best_entail) if math.isfinite(best_entail) else float("nan"),
        "rougeL_recall": float(best_rouge),
        "support_score": float(best_support),
        "evidence_f1": float(evidence_f1),
        "answer_f1": float(best_ans_f1),
        "retrieval_label_reason": path,
        "best_doc_idx": int(best_doc_idx),
        "best_alias": str(best_alias),
    }


def save_crc_ready(out_path: str, rows: List[Dict[str, Any]]) -> None:
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "wb") as f:
        pickle.dump(rows, f)
    logger.info("[collect_crc_ready_rag] wrote %d examples to %s", len(rows), out_path)


def _log_text(value: Any, limit: int = 160) -> str:
    text = str(value or "").replace("\n", " ").replace("\r", " ").strip()
    if len(text) <= limit:
        return text
    return text[: limit - 3] + "..."


def _log_docs(docs: Any, limit: int = 2, text_limit: int = 140) -> str:
    if not isinstance(docs, list) or not docs:
        return "[]"
    parts: List[str] = []
    for d in docs[:limit]:
        if not isinstance(d, dict):
            continue
        rank = d.get("rank", "?")
        title = _log_text(d.get("title", "") or "", 60)
        score = d.get("score", None)
        score_s = f"{float(score):.4f}" if score is not None else "na"
        text = _log_text(d.get("text", "") or "", text_limit)
        parts.append(f"rank={rank} score={score_s} title={title!r} text={text!r}")
    return " | ".join(parts) if parts else "[]"


def _log_doc_at(docs: Any, idx: Any, text_limit: int = 180) -> str:
    try:
        i = int(idx)
    except Exception:
        return "[]"
    if not isinstance(docs, list) or i < 0 or i >= len(docs):
        return "[]"
    d = docs[i]
    if not isinstance(d, dict):
        return "[]"
    title = _log_text(d.get("title", "") or "", 80)
    score = d.get("score", None)
    score_s = f"{float(score):.4f}" if score is not None else "na"
    text = _log_text(d.get("text", "") or "", text_limit)
    return f"rank={d.get('rank', i)} score={score_s} title={title!r} text={text!r}"


# ------------------------- Stable random order -------------------------


def stable_random_order(examples: List[QAExample], seed: int) -> List[QAExample]:
    """
    Research-grade randomness:
    - sort by id (stable base)
    - shuffle with fixed seed (stable permutation)
    """
    exs = sorted(examples, key=lambda e: str(e.id))
    rng = random.Random(seed)
    rng.shuffle(exs)
    return exs


# ------------------------- Main -------------------------


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--corpus", type=str, required=True)
    parser.add_argument("--output", type=str, required=True)

    parser.add_argument("--q_field", type=str, default="question")
    parser.add_argument("--a_field", type=str, default="answer")
    parser.add_argument("--id_field", type=str, default="id")
    parser.add_argument("--max_examples", type=int, default=-1)

    parser.add_argument("--model_name", type=str, default="distilgpt2")
    parser.add_argument("--num_samples", type=int, default=4)

    parser.add_argument("--provider", type=str, choices=["hf", "openai"], default="hf")
    parser.add_argument("--openai_model", type=str, default=None)

    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top_p", type=float, default=0.95)
    parser.add_argument("--max_new_tokens", type=int, default=64)

    parser.add_argument("--entailment_mode", type=str, choices=["hf", "openai"], default="hf")
    parser.add_argument("--entailment_hf_model", type=str, default="roberta-large-mnli")
    parser.add_argument("--entailment_openai_model", type=str, default="gpt-4o-mini")

    parser.add_argument("--support_threshold", type=float, default=0.5)
    parser.add_argument("--f1_evidence_threshold", type=float, default=0.35)
    parser.add_argument("--correct_f1_threshold", type=float, default=0.5)
    parser.add_argument("--rouge_threshold", type=float, default=0.30)
    parser.add_argument("--max_aliases", type=int, default=8)

    parser.add_argument("--telemetry_path", type=str, default=None)
    parser.add_argument("--telemetry_tier", type=str, default="offline_collect_crc")

    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--top_k", type=int, default=3)
    parser.add_argument(
        "--retriever_kind", type=str,
        default="bm25_lucene",
        choices=["bm25_lucene", "dpr"],
        help="Retriever backend: bm25_lucene (sparse, paper default) or dpr (dense).",
    )
    parser.add_argument("--dense_cache_dir", type=str, default="data/corpus")
    parser.add_argument("--dense_batch_size", type=int, default=16)

    parser.add_argument("--checkpoint_path", type=str, default=None)
    parser.add_argument("--checkpoint_every", type=int, default=100)
    parser.add_argument("--dense_store_dtype", type=str, default="fp32", choices=["fp32", "fp16"])
    parser.add_argument("--dense_shard_size", type=int, default=100000)
    parser.add_argument("--dense_search_batch_docs", type=int, default=50000)
    parser.add_argument("--dense_search_device", type=str, default="auto", choices=["auto", "cpu", "cuda", "mps"])

    # IMPORTANT: this seed controls both stable order + stable subset
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    if args.workers != 1:
        logger.warning("This script is written for workers=1 for determinism. Forcing workers=1.")
        args.workers = 1

    # ---------- Resume from checkpoint ----------
    ckpt_path = args.checkpoint_path or (args.output + ".ckpt.pkl")
    rows: List[Dict[str, Any]] = []
    seen_ids: set[str] = set()

    if ckpt_path and os.path.exists(ckpt_path):
        with open(ckpt_path, "rb") as f:
            rows = pickle.load(f)
        seen_ids = {str(r.get("id")) for r in rows if "id" in r}
        logger.info("[collect_crc_ready_rag] resume: loaded %d rows from %s", len(rows), ckpt_path)

    # ---------- Load data ----------
    all_examples = load_qa_jsonl(args.dataset, args.q_field, args.a_field, args.id_field)
    logger.info("[collect_crc_ready_rag] loaded %d QA examples from %s", len(all_examples), args.dataset)

    # Stable random order (research-grade)
    all_examples = stable_random_order(all_examples, seed=args.seed)

    # Stable subset selection (if requested): take first K from the stable random order
    if args.max_examples > 0 and len(all_examples) > args.max_examples:
        all_examples = all_examples[: args.max_examples]
        logger.info("[collect_crc_ready_rag] using stable subset max_examples=%d", args.max_examples)

    # Skip already seen (resume-safe)
    if seen_ids:
        before = len(all_examples)
        all_examples = [ex for ex in all_examples if str(ex.id) not in seen_ids]
        logger.info(
            "[collect_crc_ready_rag] resume: skipping %d already-done, remaining=%d",
            before - len(all_examples),
            len(all_examples),
        )



    if args.retriever_kind == "bm25_lucene":
        corpus_texts = load_corpus(args.corpus)
        logger.info("[collect_crc_ready_rag] loaded %d corpus chunks from %s", len(corpus_texts), args.corpus)
        from ur_rag.lucene_bm25 import LuceneBM25Retriever
        corpus_tag = os.path.splitext(os.path.basename(args.corpus))[0]

        retriever = LuceneBM25Retriever(
            corpus_texts=corpus_texts,
            index_dir=os.path.join(args.dense_cache_dir, f"lucene_bm25_index.{corpus_tag}"),
            k1=1.2,
            b=0.75,
            threads=4,
        )
        logger.info("[collect_crc_ready_rag] using sparse retriever: Lucene BM25")
    else:  # dpr
        retriever = make_dpr_retriever_from_corpus(
            args.corpus,
            cache_dir=args.dense_cache_dir,
            batch_size=args.dense_batch_size,
            shard_size=args.dense_shard_size,
            search_batch_docs=args.dense_search_batch_docs,
            store_dtype=args.dense_store_dtype,
            search_device=args.dense_search_device,
        )
        logger.info(
            "[collect_crc_ready_rag] using dense retriever: DPR | corpus-backed shards | shard_size=%d search_batch_docs=%d dtype=%s device=%s",
            args.dense_shard_size,
            args.dense_search_batch_docs,
            args.dense_store_dtype,
            args.dense_search_device,
        )

    cfg = RAGBackendConfig(
        model_name=args.model_name,
        provider=args.provider,
        openai_model=args.openai_model,
        num_samples=args.num_samples,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k_docs=args.top_k,
        max_new_tokens=args.max_new_tokens,
    )
    rag = RAGBackend(cfg, retriever)

    ent_verifier = EntailmentVerifier(
        mode=args.entailment_mode,
        hf_model_name=args.entailment_hf_model,
        openai_model=args.entailment_openai_model,
    )
    support_scorer = EvidenceSupportScorer(ent_verifier)

    telemetry_writer = TelemetryWriter(args.telemetry_path) if args.telemetry_path else None

    # ---------- Worker function ----------
    def process_one(ex: QAExample) -> Tuple[Dict[str, Any], Dict[str, Any], Any]:
        def _run_one() -> Dict[str, Any]:
            result = rag.run(ex.question)
            dev = getattr(rag, "device", None)
            if getattr(dev, "type", None) == "mps":
                torch.mps.empty_cache()
            return {"result": result}

        out, rec = measure_call(tier=args.telemetry_tier, query=ex.question, fn=_run_one)
        result = out["result"]

        docs: List[Document] = list(getattr(result, "documents", []) or [])
        pred_answer: str = getattr(result, "answer", "") or ""

        backend_r = _safe_float(getattr(result, "retrieval_score", None), default=float("nan"))
        retrieval_score = float(retriever.compute_confidence(docs, args.top_k)) if not math.isfinite(backend_r) else backend_r

        raw_se = getattr(result, "semantic_entropy", None)
        meta = _get_meta(result)

        prompt_tokens = _safe_int(meta.get("llm_prompt_tokens", 0), default=0)
        completion_tokens = _safe_int(meta.get("llm_completion_tokens", 0), default=0)
        total_tokens = _safe_int(meta.get("llm_total_tokens", 0), default=0)

        se_valid = int(meta.get("se_valid", 0))
        se_n_clusters = _safe_int(meta.get("se_n_clusters", None), default=-1)
        if se_n_clusters == 0:
            se_valid = 0

        semantic_entropy = float("nan")
        if se_valid == 1:
            se_val = _safe_float(raw_se, default=float("nan"))
            if math.isfinite(se_val) and se_val >= 0.0:
                semantic_entropy = float(min(se_val, 1e6))
            else:
                se_valid = 0
                semantic_entropy = float("nan")

        labels = compute_labels(
            gold_answers=ex.answers,
            pred_answer=pred_answer,
            docs=docs,
            support_scorer=support_scorer,
            support_threshold=args.support_threshold,
            f1_evidence_threshold=args.f1_evidence_threshold,
            correct_f1_threshold=args.correct_f1_threshold,
            rouge_threshold=args.rouge_threshold,
            max_aliases_for_support=args.max_aliases,
        )

        docs_dump = serialize_docs(docs, 2500)

        pred_support = 0.0
        if pred_answer.strip():
            try:
                pred_support = _safe_float(
                    support_scorer.max_over_docs(docs, pred_answer).get("support", 0.0),
                    default=0.0,
                )
            except Exception:
                pred_support = 0.0

        se_p_max_cluster = _safe_float(meta.get("se_p_max_cluster", None), default=float("nan"))
        se_p_top2_gap = _safe_float(meta.get("se_p_top2_gap", None), default=float("nan"))
        if math.isfinite(se_p_max_cluster):
            se_p_max_cluster = float(min(1.0, max(0.0, se_p_max_cluster)))
        if math.isfinite(se_p_top2_gap):
            se_p_top2_gap = float(min(1.0, max(0.0, se_p_top2_gap)))

        avg_logp = _safe_float(meta.get("avg_logp", None), default=float("nan"))
        min_logp = _safe_float(meta.get("min_logp", None), default=float("nan"))

        answer_len = len(normalize_text(pred_answer).split())
        refusal = is_refusal_text(pred_answer)

        gold_answer_canonical = ex.answers[0] if ex.answers else ""
        gold_aliases_all = ex.answers[:]
        aliases_used = ex.answers[: args.max_aliases]

        row: Dict[str, Any] = {
            "id": ex.id,
            "question": ex.question,
            "retrieval_score": float(retrieval_score),
            "semantic_entropy": float(semantic_entropy),
            "fail_ret": int(labels["fail_ret"]),
            "fail_gen": int(labels["fail_gen"]),
            "is_correct": int(labels["is_correct"]),
            "entail_score": float(labels["entail_score"]),
            "rougeL_recall": float(labels["rougeL_recall"]),
            "support_score": float(labels["support_score"]),
            "evidence_f1": float(labels["evidence_f1"]),
            "answer_f1": float(labels["answer_f1"]),
            "pred_answer_support": float(pred_support),
            "se_n_clusters": int(se_n_clusters),
            "se_p_max_cluster": float(se_p_max_cluster),
            "se_p_top2_gap": float(se_p_top2_gap),
            "avg_logp": float(avg_logp) if math.isfinite(avg_logp) else float("nan"),
            "min_logp": float(min_logp) if math.isfinite(min_logp) else float("nan"),
            "answer_len": int(answer_len),
            "refusal": int(refusal),
            "se_valid": int(se_valid),
            "se_bad": int(meta.get("se_bad", 0)),
            "se_capped": int(meta.get("se_capped", 0)),
            "fail_sys": 0,
            "failed": 0,
            "top_k_docs": int(cfg.top_k_docs),
            "llm_prompt_tokens": int(prompt_tokens),
            "llm_completion_tokens": int(completion_tokens),
            "llm_total_tokens": int(total_tokens),
            "gold_answer_canonical": gold_answer_canonical,
            "gold_aliases_all": gold_aliases_all,
            "gold_aliases_used": aliases_used,
            "pred_answer": pred_answer,
            "docs": docs_dump,
        }

        extra: Dict[str, Any] = {
            "id": ex.id,
            "pred_answer": pred_answer,
            "model_name": args.model_name,
            "provider": args.provider,
            "openai_model": args.openai_model,
            "retrieval_score": float(retrieval_score),
            "semantic_entropy": float(semantic_entropy) if math.isfinite(semantic_entropy) else float("nan"),
            "fail_ret": int(labels["fail_ret"]),
            "fail_gen": int(labels["fail_gen"]),
            "is_correct": int(labels["is_correct"]),
            "gold_aliases_used": aliases_used,
            "docs": docs_dump,
            "retrieval_label_reason": labels.get("retrieval_label_reason", ""),
            "best_doc_idx": int(labels.get("best_doc_idx", -1)),
            "best_alias": labels.get("best_alias", ""),
            "llm_prompt_tokens": int(prompt_tokens),
            "llm_completion_tokens": int(completion_tokens),
            "llm_total_tokens": int(total_tokens),
            "gold_answer_canonical": gold_answer_canonical,
            "gold_aliases_all": gold_aliases_all,
        }

        return row, extra, rec

    # ---------- Run collection ----------
    n_total = len(all_examples)
    logger.info(
        "[collect_crc_ready_rag] starting collection over %d examples | seed=%d | max_examples=%d | ckpt_every=%d",
        n_total,
        args.seed,
        args.max_examples,
        args.checkpoint_every,
    )

    for ex in tqdm(all_examples, total=n_total):
        try:
            row, extra, rec = process_one(ex)
        except Exception as e:
            logger.exception("[collect_crc_ready_rag] FAILED id=%s: %s", getattr(ex, "id", "unknown"), e)
            row = {
                "id": getattr(ex, "id", "unknown"),
                "question": getattr(ex, "question", ""),
                "retrieval_score": float("nan"),
                "semantic_entropy": float("nan"),
                "fail_ret": -1,
                "fail_gen": 0,
                "is_correct": 0,
                "se_valid": 0,
                "se_n_clusters": 0,
                "fail_sys": 1,
                "failed": 1,
                "error": str(e),
                "top_k_docs": int(cfg.top_k_docs),
            }
            extra = {}
            rec = None

        rows.append(row)

        if telemetry_writer is not None and rec is not None:
            rec.extra = extra
            telemetry_writer.write(rec)

        r = float(row.get("retrieval_score", float("nan")))
        s = float(row.get("semantic_entropy", float("nan")))
        logger.info(
            "[collect_crc_ready_rag] done ID=%s | ret=%s se=%s fail_ret=%d fail_gen=%d correct=%d fail_sys=%d | pred=%r | gold=%r",
            row.get("id", ""),
            f"{r:.4f}" if math.isfinite(r) else "nan",
            f"{s:.4f}" if math.isfinite(s) else "nan",
            int(row.get("fail_ret", 0)),
            int(row.get("fail_gen", 0)),
            int(row.get("is_correct", 0)),
            int(row.get("fail_sys", 0)),
            _log_text(row.get("pred_answer", "")),
            _log_text(row.get("gold_answer_canonical", "")),
        )
        if int(row.get("fail_ret", 0)) == 1 or int(row.get("fail_gen", 0)) == 1:
            logger.info(
                "[collect_crc_ready_rag] docs ID=%s | label_reason=%s support=%.4f rouge=%.4f evidence_f1=%.4f answer_f1=%.4f | best_doc_idx=%s best_alias=%r | best_doc=%s | top_docs=%s",
                row.get("id", ""),
                row.get("retrieval_label_reason", ""),
                float(row.get("support_score", 0.0)),
                float(row.get("rougeL_recall", 0.0)),
                float(row.get("evidence_f1", 0.0)),
                float(row.get("answer_f1", 0.0)),
                extra.get("best_doc_idx", -1),
                _log_text(extra.get("best_alias", ""), 80),
                _log_doc_at(row.get("docs", []), extra.get("best_doc_idx", -1)),
                _log_docs(row.get("docs", [])),
            )

        maybe_checkpoint(rows, ckpt_path=ckpt_path, every_n=args.checkpoint_every)

    save_crc_ready(args.output, rows)
    if ckpt_path:
        atomic_pickle_dump(ckpt_path, rows)
        logger.info("[collect_crc_ready_rag] final checkpoint saved -> %s", ckpt_path)


if __name__ == "__main__":  # pragma: no cover
    main()
