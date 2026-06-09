#!/usr/bin/env python
"""
ur_rag: UR-RAG inference CLI (Unified risk-controlled RAG).

Single production inference contract:
  - Offline produces UnifiedPolicy JSON.
  - Online/CLI loads UnifiedPolicy and applies it through CRAGUnifiedController.
  - Backends MUST return RAGResult (or dict that is convertible to RAGResult).

Backend plugin factory spec:
  "module:function" returning an object with `.run(query: str) -> RAGResult` or dict
  dict must include: answer, documents, retrieval_score, semantic_entropy, meta (optional)
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from typing import Any, Callable, Dict, List, Optional

from ur_rag.offline import load_unified_policy
from ur_rag.online import CRAGUnifiedController
from ur_rag.rag_backend import RAGBackend, RAGBackendConfig
from ur_rag.retriever import Retriever
from ur_rag.rag_types import Document, RAGResult
from ur_rag.telemetry import TelemetryWriter, measure_call
from ur_rag.verifier import EntailmentVerifier, EvidenceSupportScorer


def _default_serializer(obj: Any):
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
    if hasattr(obj, "text") and hasattr(obj, "score"):
        return {"text": getattr(obj, "text", None), "score": getattr(obj, "score", None)}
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


def _load_json(path_or_inline: Optional[str]) -> Dict[str, Any]:
    if not path_or_inline:
        return {}
    s = path_or_inline.strip()
    if s.startswith("{") and s.endswith("}"):
        return json.loads(s)
    with open(s, "r", encoding="utf-8") as f:
        return json.load(f)


def _import_callable(spec: str) -> Callable[..., Any]:
    if ":" not in spec:
        raise ValueError(f"Invalid plugin spec '{spec}'. Expected 'module:function'.")
    mod_name, fn_name = spec.split(":", 1)
    mod = importlib.import_module(mod_name)
    fn = getattr(mod, fn_name, None)
    if fn is None or not callable(fn):
        raise ValueError(f"Could not import callable '{fn_name}' from '{mod_name}'.")
    return fn


def _ensure_ragresult(x: Any) -> RAGResult:
    """
    Production contract: controllers operate on RAGResult.
    For developer UX, allow dicts and convert.
    """
    if isinstance(x, RAGResult):
        return x
    if isinstance(x, dict):
        # minimal conversion; tolerate Document-like dicts
        docs = x.get("documents") or []
        norm_docs: List[Document] = []
        for i, d in enumerate(docs):
            if isinstance(d, Document):
                norm_docs.append(d)
            elif isinstance(d, dict):
                norm_docs.append(
                    Document(
                        id=str(d.get("id", i)),
                        text=str(d.get("text", d.get("contents", ""))),
                        score=float(d.get("score", 0.0)) if d.get("score") is not None else 0.0,
                    )
                )
            else:
                norm_docs.append(Document(id=str(i), text=str(d), score=0.0))

        return RAGResult(
            answer=x.get("answer"),
            documents=norm_docs,
            retrieval_score=x.get("retrieval_score"),
            semantic_entropy=x.get("semantic_entropy"),
            meta=x.get("meta") if isinstance(x.get("meta"), dict) else {},
            samples=x.get("samples"),
            timings=x.get("timings"),
        )
    raise TypeError("Backend.run must return RAGResult or a dict convertible to RAGResult.")


class _BackendAdapter:
    """
    Wrap plugin backends so controller always receives a proper RAGResult.
    """
    def __init__(self, backend: Any):
        self._b = backend

    def run(self, query: str) -> RAGResult:
        out = self._b.run(query)
        return _ensure_ragresult(out)


def _build_reference_backend(
    *,
    retriever: Retriever,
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


def _make_backend(
    *,
    kind: str,
    plugin_spec: Optional[str],
    plugin_cfg: Dict[str, Any],
    reference_retriever: Optional[Retriever],
    provider: str,
    model: str,
    openai_model: Optional[str],
    num_samples: int,
    temperature: float,
    top_p: float,
    max_new_tokens: int,
    top_k_docs: int,
    max_context_chars: int,
) -> Any:
    if plugin_spec:
        factory = _import_callable(plugin_spec)
        backend = factory(**plugin_cfg)
        run_fn = getattr(backend, "run", None)
        if run_fn is None or not callable(run_fn):
            raise ValueError(f"{kind} backend from '{plugin_spec}' must expose `.run(query)`.")
        return _BackendAdapter(backend)

    if reference_retriever is None:
        raise ValueError(
            f"{kind} backend not configured. Provide --{kind}_backend module:function "
            f"(see examples/my_backend.py for the plugin contract)."
        )

    return _build_reference_backend(
        retriever=reference_retriever,
        provider=provider,
        model_name=model,
        openai_model=openai_model,
        num_samples=num_samples,
        temperature=temperature,
        top_p=top_p,
        max_new_tokens=max_new_tokens,
        top_k_docs=top_k_docs,
        max_context_chars=max_context_chars,
    )


def main(argv: Optional[List[str]] = None) -> None:
    p = argparse.ArgumentParser(
        prog="ur_rag",
        description="UR-RAG inference (Unified risk-controlled RAG).",
    )

    p.add_argument("--cheap_policy", type=str, required=True)
    p.add_argument("--exp_policy", type=str, required=True)

    p.add_argument("--pretty", action="store_true")
    p.add_argument("--json", action="store_true")
    p.add_argument("--repl", action="store_true")
    p.add_argument("--telemetry_path", type=str, default=None)

    p.add_argument("query", type=str, nargs="?", default=None)

    p.add_argument("--cheap_backend", type=str, default=None)
    p.add_argument("--exp_backend", type=str, default=None)
    p.add_argument("--cheap_backend_cfg", type=str, default=None)
    p.add_argument("--exp_backend_cfg", type=str, default=None)

    p.add_argument("--cheap_provider", type=str, choices=["hf", "openai"], default="openai")
    p.add_argument("--exp_provider", type=str, choices=["hf", "openai"], default="openai")
    p.add_argument("--cheap_model", type=str, default="distilgpt2") #mistralai/Mistral-7B-Instruct-v0.3
    p.add_argument("--exp_model", type=str, default="gpt2")
    p.add_argument("--cheap_openai_model", type=str, default="gpt-4o-mini")
    p.add_argument("--exp_openai_model", type=str, default="gpt-4.1-mini")

    p.add_argument("--cheap_num_samples", type=int, default=4)
    p.add_argument("--cheap_temperature", type=float, default=0.7)
    p.add_argument("--cheap_top_p", type=float, default=0.95)
    p.add_argument("--cheap_max_new_tokens", type=int, default=64)

    p.add_argument("--exp_num_samples", type=int, default=4)
    p.add_argument("--exp_temperature", type=float, default=0.7)
    p.add_argument("--exp_top_p", type=float, default=0.95)
    p.add_argument("--exp_max_new_tokens", type=int, default=64)

    p.add_argument("--top_k_docs", type=int, default=2)
    p.add_argument("--max_context_chars", type=int, default=4000)

    # Support scorer
    p.add_argument("--enable_support", action="store_true")
    p.add_argument("--entailment_mode", type=str, choices=["hf"], default="hf")
    p.add_argument("--entailment_hf_model", type=str, default="microsoft/deberta-v2-xlarge-mnli")
    p.add_argument("--entailment_openai_model", type=str, default="gpt-4o-mini")

    args = p.parse_args(argv)

    reference_retriever: Optional[Retriever] = None

    cheap_cfg = _load_json(args.cheap_backend_cfg)
    exp_cfg = _load_json(args.exp_backend_cfg)

    cheap_backend = _make_backend(
        kind="cheap",
        plugin_spec=args.cheap_backend,
        plugin_cfg=cheap_cfg,
        reference_retriever=reference_retriever,
        provider=args.cheap_provider,
        model=args.cheap_model,
        openai_model=args.cheap_openai_model,
        num_samples=args.cheap_num_samples,
        temperature=args.cheap_temperature,
        top_p=args.cheap_top_p,
        max_new_tokens=args.cheap_max_new_tokens,
        top_k_docs=args.top_k_docs,
        max_context_chars=args.max_context_chars,
    )
    exp_backend = _make_backend(
        kind="exp",
        plugin_spec=args.exp_backend,
        plugin_cfg=exp_cfg,
        reference_retriever=reference_retriever,
        provider=args.exp_provider,
        model=args.exp_model,
        openai_model=args.exp_openai_model,
        num_samples=args.exp_num_samples,
        temperature=args.exp_temperature,
        top_p=args.exp_top_p,
        max_new_tokens=args.exp_max_new_tokens,
        top_k_docs=args.top_k_docs,
        max_context_chars=args.max_context_chars,
    )

    cheap_policy = load_unified_policy(args.cheap_policy)
    exp_policy = load_unified_policy(args.exp_policy)

    support_scorer = None
    if args.enable_support:
        ent = EntailmentVerifier(
            mode=args.entailment_mode,
            hf_model_name=args.entailment_hf_model,
            openai_model=args.entailment_openai_model,
        )
        support_scorer = EvidenceSupportScorer(ent)

    controller = CRAGUnifiedController(
        cheap_policy=cheap_policy,
        exp_policy=exp_policy,
        cheap_backend=cheap_backend,
        expensive_backend=exp_backend,
        support_scorer=support_scorer,
    )

    writer = TelemetryWriter(args.telemetry_path) if args.telemetry_path else None

    def run_once(q: str) -> Dict[str, Any]:
        if writer is not None:
            result, rec = measure_call(
                tier="controller",
                query=q,
                fn=lambda: controller.infer(q),
            )
            raw = result.get("raw") or {}
            scores = result.get("scores") or {}
            rec.extra = {
                "policy": "unified",
                "tier_decision": result.get("tier"),
                "escalated": result.get("escalated"),
                "scores": scores,
                "support_enabled": bool(support_scorer is not None),
                "cheap": _ragres_to_telemetry_blob(raw.get("cheap")),
                "expensive": _ragres_to_telemetry_blob(raw.get("expensive")),
                "warnings": (result.get("debug") or {}).get("warnings", []),
            }
            writer.write(rec)
            return result
        return controller.infer(q)

    def emit(result: Dict[str, Any]) -> None:
        if args.json or args.pretty:
            if args.pretty:
                print(json.dumps(result, indent=2, default=_default_serializer))
            else:
                print(json.dumps(result, default=_default_serializer))
            return

        # Human readable (stable)
        tier = result.get("tier")
        escalated = bool(result.get("escalated"))
        decision = "Escalated" if escalated and tier == "expensive" else "Cheap" if tier == "cheap" else "Abstained"
        print(f"gate decision: {decision} tier={tier} escalated={escalated}")

        scores = result.get("scores") or {}
        if scores.get("retrieval_score") is not None:
            print(f"retrieval_score={float(scores['retrieval_score']):.4f}")
        if scores.get("semantic_entropy") is not None:
            print(f"semantic_entropy={float(scores['semantic_entropy']):.4f}")
        if scores.get("unified_risk") is not None:
            print(f"unified_risk={float(scores['unified_risk']):.4f}")

        warns = (result.get("debug") or {}).get("warnings") or []
        if warns:
            print("\nwarnings:")
            for w in warns:
                print(f"- {w}")

        print("\nanswer:\n" + str(result.get("answer")))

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

    if not args.query:
        print("Error: provide a query or use --repl", file=sys.stderr)
        sys.exit(2)

    emit(run_once(args.query))


if __name__ == "__main__":
    main()
