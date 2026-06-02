# ur_rag/rag_backend.py
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Literal, Optional, Dict, Any
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .devices import get_default_device, get_default_dtype
from .rag_types import Document, RAGResult
from .retriever import Retriever
from .se_calculator import SemanticEntropyCalculator
import logging
logger = logging.getLogger(__name__)


# OpenAI client is optional; only needed when provider="openai"
try:
    from openai import OpenAI  # type: ignore
except Exception:  # pragma: no cover
    OpenAI = None  # type: ignore


@dataclass
class RAGBackendConfig:
    model_name: str = "distilgpt2"          # HF model name (used when provider="hf")
    provider: Literal["hf", "openai"] = "hf"
    openai_model: Optional[str] = None      # e.g. "gpt-4o-mini", "gpt-4.1-mini"
    num_samples: int = 4
    temperature: float = 0.7
    top_p: float = 0.95
    top_k_docs: int = 5
    max_context_chars: int = 4000
    max_new_tokens: int = 64



class RAGBackend:
    """Single RAG tier: retrieval + LLM + JLKO semantic entropy (SE)."""

    def __init__(self, cfg: RAGBackendConfig, retriever: Retriever):
        self.cfg = cfg
        self.retriever = retriever

        # Device/dtype still matter for HF; harmless for OpenAI
        self.device = get_default_device()
        self.dtype = get_default_dtype()
        if self.device.type == "mps":
            self.dtype = torch.float32

        logger.info(
            "Initializing RAGBackend: provider=%s, model_name=%s, openai_model=%s, "
            "device=%s, dtype=%s, num_samples=%d, top_k_docs=%d, max_new_tokens=%d",
            cfg.provider,
            cfg.model_name,
            cfg.openai_model,
            self.device,
            self.dtype,
            cfg.num_samples,
            cfg.top_k_docs,
            cfg.max_new_tokens,
        )

        # HF-specific state
        self.tokenizer: Optional[AutoTokenizer] = None
        self.model: Optional[AutoModelForCausalLM] = None

        # OpenAI-specific state
        self.openai_client = None

        if cfg.provider == "hf":
            self.tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
            if self.tokenizer.pad_token_id is None:
                if self.tokenizer.eos_token_id is not None:
                    self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
                    logger.debug(
                        "Tokenizer had no pad_token; using eos_token_id=%sn as pad",
                        self.tokenizer.eos_token_id,
                    )
                else:
                    self.tokenizer.add_special_tokens({"pad_token": "[PAD]"})
                    logger.debug(
                        "Tokenizer had no pad_token and no eos_token; added [PAD] id=%s",
                        self.tokenizer.pad_token_id,
                    )

            load_start = time.time()
            self.model = AutoModelForCausalLM.from_pretrained(cfg.model_name, torch_dtype=self.dtype)
            self.model.to(self.device)
            self.model.eval()
            if len(self.tokenizer) > self.model.get_input_embeddings().num_embeddings:
                self.model.resize_token_embeddings(len(self.tokenizer))
            load_time = time.time() - load_start

            try:
                n_params = sum(p.numel() for p in self.model.parameters())
            except Exception:
                n_params = -1

            logger.info(
                "Loaded HF model=%s on device=%s in %.2fs (params≈%.3fM)",
                cfg.model_name,
                self.device,
                load_time,
                n_params / 1e6 if n_params > 0 else -1.0,
            )

        elif cfg.provider == "openai":
            if OpenAI is None:
                raise ImportError(
                    "openai package is not installed but provider='openai' was requested. "
                    "Run `pip install openai` and set OPENAI_API_KEY."
                )
            if not cfg.openai_model:
                raise ValueError("RAGBackendConfig.openai_model must be set when provider='openai'.")
            self.openai_client = OpenAI()
            logger.info("Initialized OpenAI client with model=%s", cfg.openai_model)
        else:  # pragma: no cover
            raise ValueError(f"Unknown provider: {cfg.provider!r}")

        self.se_calculator = SemanticEntropyCalculator()

        self._last_usage: Dict[str, int] = {
            "llm_prompt_tokens": 0,
            "llm_completion_tokens": 0,
            "llm_total_tokens": 0,
        }

    # ------------------------------------------------------------------ utils
    def _build_context(self, query: str, docs: List[Document]) -> str:
        if not docs:
            return f"Question: {query}\nAnswer:"

        docs = docs[: self.cfg.top_k_docs]

        parts = [f"Question: {query}", "", "Retrieved QA examples as `context`:"]
        total_chars = sum(len(p) + 1 for p in parts)

        for i, d in enumerate(docs, start=1):
            block_text = "\n".join([f"Example {i}:", d.text, ""])
            if total_chars + len(block_text) + 1 > self.cfg.max_context_chars:
                break
            parts.append(f"Example {i}:")
            parts.append(d.text)
            parts.append("")
            total_chars += len(block_text) + 1

        parts += ["Now answer the original question above followusinging the given `context`.", " ", "Answer:"]

        context = "\n".join(parts)

        if len(context) > self.cfg.max_context_chars:
            context = context[: self.cfg.max_context_chars]
            last_nl = context.rfind("\n")
            if last_nl > 0:
                context = context[:last_nl]

        return context

    # ----------------------------------------------------------------- LLM calls
    @torch.no_grad()
    def _generate_samples(self, prompt: str) -> List[str]:
        # reset usage for this call
        self._last_usage = {
            "llm_prompt_tokens": 0,
            "llm_completion_tokens": 0,
            "llm_total_tokens": 0,
        }

        if self.cfg.provider == "hf":

            if self.tokenizer is None or self.model is None:
                raise RuntimeError("HF tokenizer/model not initialized")

            if self.tokenizer.pad_token_id is None:
                if self.tokenizer.eos_token_id is not None:
                    self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
                else:
                    self.tokenizer.add_special_tokens({"pad_token": "[PAD]"})

            encoded = self.tokenizer(prompt, return_tensors="pt", truncation=True).to(self.device)
            input_len = int(encoded["input_ids"].shape[1])

            outputs = self.model.generate(
                **encoded,
                do_sample=True,
                temperature=self.cfg.temperature,
                top_p=self.cfg.top_p,
                max_new_tokens=self.cfg.max_new_tokens,
                num_return_sequences=self.cfg.num_samples,
                pad_token_id=self.tokenizer.pad_token_id,
            )

            samples: List[str] = []
            completion_toks = 0

            # HF note: prompt is repeated for each returned sequence
            prompt_toks = input_len * int(outputs.shape[0])

            for seq in outputs:
                ans_ids = seq[input_len:]
                completion_toks += int(ans_ids.shape[0])

                text = self.tokenizer.decode(ans_ids, skip_special_tokens=True).strip()
                if text:
                    samples.append(text)

            total_toks = int(prompt_toks + completion_toks)
            self._last_usage = {
                "llm_prompt_tokens": int(prompt_toks),
                "llm_completion_tokens": int(completion_toks),
                "llm_total_tokens": int(total_toks),
            }
            return samples

        if self.cfg.provider == "openai":
            if self.openai_client is None:
                raise RuntimeError("OpenAI client not initialized")

            sys_msg = (
                "You are a helpful QA assistant. Answer concisely and factually."
                " When asked multiple times, use slightly different wording each time while keeping"
                " the meaning and final answer consistent."
            )

            messages = [
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": prompt},
            ]

            samples: List[str] = []
            prompt_toks = 0
            completion_toks = 0
            total_toks = 0

            resp = self.openai_client.chat.completions.create(
                model=self.cfg.openai_model,
                messages=messages,
                n=self.cfg.num_samples,
                temperature=self.cfg.temperature,
                top_p=self.cfg.top_p,
                max_tokens=self.cfg.max_new_tokens,
            )

            # token accounting
            if getattr(resp, "usage", None):
                prompt_toks += int(getattr(resp.usage, "prompt_tokens", 0) or 0)
                completion_toks += int(getattr(resp.usage, "completion_tokens", 0) or 0)
                total_toks += int(getattr(resp.usage, "total_tokens", 0) or 0)

            # collect responses
            for choice in (resp.choices or []):
                if choice and choice.message and choice.message.content:
                    text = choice.message.content.strip()
                    if text:
                        samples.append(text)

            print(f"OpenAI generation complete: requested_samples={self.cfg.num_samples} generated_samples={len(samples)} prompt_tokens={prompt_toks} completion_tokens={completion_toks} total_tokens={total_toks}")
            # store aggregated usage across num_samples
            self._last_usage = {
                "llm_prompt_tokens": int(prompt_toks),
                "llm_completion_tokens": int(completion_toks),
                "llm_total_tokens": int(total_toks),
            }
            return samples

        raise ValueError(f"Unknown provider: {self.cfg.provider!r}")  # pragma: no cover


    @torch.no_grad()
    def _sequence_log_prob(self, prompt: str, answer: str) -> float:
        """
        Average token log p(answer | prompt) over answer tokens.

        IMPORTANT: Using a raw sum introduces length bias and makes JLKO-SE collapse.
        """
        if self.cfg.provider == "hf":
            if self.tokenizer is None or self.model is None:
                raise RuntimeError("HF tokenizer/model not initialized")

            prompt_ids = self.tokenizer(
                prompt, return_tensors="pt", truncation=True, add_special_tokens=True
            )["input_ids"][0]
            answer_ids = self.tokenizer(
                answer, return_tensors="pt", truncation=True, add_special_tokens=False
            )["input_ids"][0]

            A = int(answer_ids.shape[0])
            if A == 0:
                return float("-inf")

            input_ids = torch.cat([prompt_ids, answer_ids], dim=0).unsqueeze(0).to(self.device)

            outputs = self.model(input_ids=input_ids)
            logits = outputs.logits
            log_probs = torch.log_softmax(logits, dim=-1)

            P = int(prompt_ids.shape[0])
            total = 0.0
            for i in range(A):
                pos = P + i - 1
                if pos < 0:
                    continue
                tok = int(input_ids[0, P + i].item())
                total += float(log_probs[0, pos, tok].item())

            return float(total / max(1, A))

        if self.cfg.provider == "openai":
            # Closed-source path: implement true avg-token logprob when available.
            # Returning 0.0 makes weighting uniform across samples (still runs, but not likelihood-weighted).
            return 0.0

        raise ValueError(f"Unknown provider: {self.cfg.provider!r}")  # pragma: no cover

    # ----------------------------------------------------------------- public
    def run(self, query: str) -> RAGResult:
        t_total0 = time.perf_counter()

        # 1) retrieval
        t_retr0 = time.perf_counter()
        docs = self.retriever.retrieve(query, top_k=self.cfg.top_k_docs)
        t_retr1 = time.perf_counter()

        # 2) build context
        t_ctx0 = time.perf_counter()
        prompt = self._build_context(query, docs)
        t_ctx1 = time.perf_counter()

        # 3) generation
        t_gen0 = time.perf_counter()
        samples = self._generate_samples(prompt)
        t_gen1 = time.perf_counter()

        # 4) log-probs + JLKO SE (+ stats)
        t_se0 = time.perf_counter()
        log_probs: List[float] = [self._sequence_log_prob(prompt, s) for s in samples]
        se_val, se_stats = self.se_calculator.compute_with_stats(samples, log_probs)
        t_se1 = time.perf_counter()

        # 5) retrieval score
        retrieval_score = float(self.retriever.compute_confidence(docs, top_k=self.cfg.top_k_docs)) if docs else 0.0

        answer = samples[0] if samples else None
        t_total1 = time.perf_counter()

        # logprob summaries (HF meaningful; OpenAI uniform unless you implement)
        finite_lps = [lp for lp in log_probs if np.isfinite(lp)]
        avg_logp = float(np.mean(finite_lps)) if finite_lps else float("nan")
        min_logp = float(np.min(finite_lps)) if finite_lps else float("nan")

        timings = {
            "retrieval_sec": float(t_retr1 - t_retr0),
            "context_sec": float(t_ctx1 - t_ctx0),
            "generation_sec": float(t_gen1 - t_gen0),
            "se_sec": float(t_se1 - t_se0),
            "total_sec": float(t_total1 - t_total0),
            "n_docs": int(len(docs)),
            "n_samples": int(len(samples)),
            "prompt_chars": int(len(prompt)),
        }

        meta: Dict[str, Any] = {
            "provider": self.cfg.provider,
            "hf_model": self.cfg.model_name if self.cfg.provider == "hf" else None,
            "openai_model": self.cfg.openai_model if self.cfg.provider == "openai" else None,
            "top_k_docs": int(self.cfg.top_k_docs),
            "max_new_tokens": int(self.cfg.max_new_tokens),
            "temperature": float(self.cfg.temperature),
            "top_p": float(self.cfg.top_p),
            "avg_logp": avg_logp,
            "min_logp": min_logp,
        }

        # pass through SE stats
        meta["se_valid"] = int(se_stats.get("se_valid", 1))
        meta["se_bad"] = int(se_stats.get("se_bad", 0))
        meta["se_capped"] = int(se_stats.get("se_capped", 0))
        # token usage from generation step
        usage = getattr(self, "_last_usage", None) or {}
        meta["llm_prompt_tokens"] = int(usage.get("llm_prompt_tokens", 0) or 0)
        meta["llm_completion_tokens"] = int(usage.get("llm_completion_tokens", 0) or 0)
        meta["llm_total_tokens"] = int(usage.get("llm_total_tokens", 0) or 0)

        for k, v in se_stats.items():
            if k.startswith("se_"):
                meta[k] = v

        logger.debug(
            "RAG summary: docs=%d r=%.4f se=%.4f toks=%d gen=%.3fs se=%.3fs total=%.3fs",
            len(docs),
            retrieval_score,
            float(se_val),
            meta.get("llm_total_tokens", 0),
            timings["generation_sec"],
            timings["se_sec"],
            timings["total_sec"],
        )


        res = RAGResult(
            query=query,
            answer=answer,
            documents=docs,
            retrieval_score=retrieval_score,
            semantic_entropy=float(se_val),
            samples=samples,
        )

        try:
            setattr(res, "timings", timings)
            setattr(res, "meta", meta)
        except Exception:
            pass

        return res