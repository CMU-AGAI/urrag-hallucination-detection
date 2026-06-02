from __future__ import annotations

"""Thin adapter for peer-reviewed dense retrievers (DPR).

This version adds a corpus-backed sharded dense retriever so full NQ-open style
corpora can be indexed and searched without loading the entire corpus or the
entire embedding matrix into RAM at once.

Design goals
------------
- Preserve the retrieval definition of the original adapter:
  - same released encoders
  - same pooling
  - same exact dot-product scoring by default
- Avoid materializing 21M passages + all embeddings in RAM.
- Support exact top-k search over all passages by scanning embedding shards.
- Resume safely if shard files already exist.
- Be compatible with the repository's simple Retriever interface.

Notes on faithfulness
---------------------
- If store_dtype="fp32", the sharded retriever performs the same exact scoring
  as the original in-memory adapter, just in blocks/shards.
- If store_dtype="fp16", you save disk and bandwidth but introduce very small
  quantization error. Usually negligible, but not mathematically identical to
  fp32 baseline.
"""

import hashlib
import json
import logging
import os
import time
from array import array
from dataclasses import dataclass
from typing import Iterator, List, Literal, Optional, Sequence, Tuple

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer, DPRContextEncoder, DPRQuestionEncoder

from .devices import get_default_device
from .rag_types import Document
from .retriever import Retriever

logger = logging.getLogger(__name__)

try:
    import fcntl  # type: ignore
except Exception:
    fcntl = None  # type: ignore


def _atomic_json_dump(path: str, obj: dict) -> None:
    tmp = path + ".tmp"
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, sort_keys=True)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _safe_basename(path: str) -> str:
    base = os.path.basename(path)
    digest = hashlib.sha1(os.path.abspath(path).encode("utf-8")).hexdigest()[:8]
    return f"{base}.{digest}"


class _FileLock:
    def __init__(self, path: str) -> None:
        self.path = path
        self._fh = None

    def __enter__(self):
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        self._fh = open(self.path, "a+b")
        if fcntl is not None:
            fcntl.flock(self._fh.fileno(), fcntl.LOCK_EX)
        return self

    def __exit__(self, exc_type, exc, tb):
        try:
            if self._fh is not None and fcntl is not None:
                fcntl.flock(self._fh.fileno(), fcntl.LOCK_UN)
        finally:
            if self._fh is not None:
                self._fh.close()
                self._fh = None


def _stream_file_sha256(path: str, chunk_bytes: int = 16 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_bytes)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()[:12]


def _corpus_sig_from_file(path: str, cache_dir: str) -> str:
    st = os.stat(path)
    os.makedirs(cache_dir, exist_ok=True)
    sidecar = os.path.join(cache_dir, f"corpus_sig.{_safe_basename(path)}.json")

    if os.path.exists(sidecar):
        try:
            with open(sidecar, "r", encoding="utf-8") as f:
                rec = json.load(f)
            if (
                rec.get("path") == os.path.abspath(path)
                and int(rec.get("size", -1)) == int(st.st_size)
                and int(rec.get("mtime_ns", -1)) == int(st.st_mtime_ns)
                and isinstance(rec.get("sig"), str)
            ):
                return str(rec["sig"])
        except Exception:
            pass

    logger.info("[dense_adapters] computing corpus signature for %s", path)
    sig = _stream_file_sha256(path)
    _atomic_json_dump(
        sidecar,
        {
            "path": os.path.abspath(path),
            "size": int(st.st_size),
            "mtime_ns": int(st.st_mtime_ns),
            "sig": sig,
        },
    )
    return sig


def _corpus_sig(docs: Sequence[str]) -> str:
    h = hashlib.sha256()
    for d in docs:
        h.update((d or "").encode("utf-8", errors="ignore"))
        h.update(b"\n")
    return h.hexdigest()[:12]


def _pool_dpr(out) -> torch.Tensor:
    pooler = getattr(out, "pooler_output", None)
    if pooler is None:
        raise ValueError("DPR encoder output missing pooler_output.")
    return pooler


def _pool_cls(out) -> torch.Tensor:
    last = getattr(out, "last_hidden_state", None)
    if last is None:
        pooler = getattr(out, "pooler_output", None)
        if pooler is None:
            raise ValueError("Encoder output missing both last_hidden_state and pooler_output.")
        return pooler
    return last[:, 0, :]


PoolName = Literal["dpr_pooler", "cls"]
StoreDType = Literal["fp32", "fp16"]
SearchDevice = Literal["auto", "cpu", "cuda", "mps"]


def _dtype_to_numpy(store_dtype: StoreDType):
    return np.float32 if store_dtype == "fp32" else np.float16


def _merge_topk(
    cur_idx: np.ndarray,
    cur_scores: np.ndarray,
    new_idx: np.ndarray,
    new_scores: np.ndarray,
    k: int,
) -> Tuple[np.ndarray, np.ndarray]:
    if new_scores.size == 0:
        return cur_idx, cur_scores
    if cur_scores.size == 0:
        take = min(k, new_scores.size)
        order = np.argsort(-new_scores)[:take]
        return new_idx[order], new_scores[order]

    idx = np.concatenate([cur_idx, new_idx], axis=0)
    scores = np.concatenate([cur_scores, new_scores], axis=0)
    take = min(k, scores.size)
    part = np.argpartition(-scores, kth=take - 1)[:take]
    order = part[np.argsort(-scores[part])]
    return idx[order], scores[order]


def _iter_ranges(n: int, chunk: int) -> Iterator[Tuple[int, int]]:
    for start in range(0, n, chunk):
        yield start, min(start + chunk, n)


def _read_docs_slice(corpus_path: str, offsets: np.ndarray, start: int, end: int) -> List[str]:
    docs: List[str] = []
    with open(corpus_path, "rb") as f:
        for off in offsets[start:end]:
            f.seek(int(off))
            line = f.readline()
            docs.append(line.decode("utf-8", errors="ignore").strip())
    return docs


def _read_docs_by_indices(corpus_path: str, offsets: np.ndarray, doc_ids: Sequence[int]) -> List[str]:
    docs: List[str] = []
    with open(corpus_path, "rb") as f:
        for idx in doc_ids:
            f.seek(int(offsets[int(idx)]))
            line = f.readline()
            docs.append(line.decode("utf-8", errors="ignore").strip())
    return docs


@dataclass
class HFEncoder:
    model_name: str
    max_length: int = 256
    batch_size: int = 16
    normalize: bool = False
    pool: PoolName = "cls"

    def __post_init__(self) -> None:
        self.device = get_default_device()
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)

        name = self.model_name.lower()
        if "dpr-question_encoder" in name:
            self.model = DPRQuestionEncoder.from_pretrained(self.model_name)
        elif "dpr-ctx_encoder" in name or "dpr-context_encoder" in name:
            self.model = DPRContextEncoder.from_pretrained(self.model_name)
        else:
            self.model = AutoModel.from_pretrained(self.model_name)

        self.model.to(self.device).eval()

        if self.pool == "dpr_pooler":
            self._pool_fn = _pool_dpr
        elif self.pool == "cls":
            self._pool_fn = _pool_cls
        else:
            raise ValueError(f"Unknown pool strategy: {self.pool}")

    @torch.no_grad()
    def encode(self, texts: Sequence[str]) -> np.ndarray:
        vecs: List[np.ndarray] = []
        for i in range(0, len(texts), self.batch_size):
            batch = list(texts[i : i + self.batch_size])
            t = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            t = {k: v.to(self.device) for k, v in t.items()}

            out = self.model(**t)
            v = self._pool_fn(out).float()

            if self.normalize:
                v = v / (v.norm(dim=1, keepdim=True) + 1e-12)

            vecs.append(v.detach().cpu().numpy().astype("float32"))

            if getattr(self.device, "type", None) == "mps":
                torch.mps.empty_cache()

        return np.vstack(vecs) if vecs else np.zeros((0, 0), dtype="float32")


@dataclass
class DenseBiEncoderAdapter(Retriever):
    docs: Sequence[str]
    query_encoder: HFEncoder
    ctx_encoder: HFEncoder
    cache_dir: str = "data/corpus"
    use_gpu_search: bool = True
    doc_embs_dtype: StoreDType = "fp32"

    def __post_init__(self) -> None:
        os.makedirs(self.cache_dir, exist_ok=True)
        sig = _corpus_sig(self.docs)
        tag = self.ctx_encoder.model_name.replace("/", "_")
        param_tag = (
            f"ml{self.ctx_encoder.max_length}_"
            f"norm{int(self.ctx_encoder.normalize)}_"
            f"pool{self.ctx_encoder.pool}"
        )
        self._emb_path = os.path.join(self.cache_dir, f"dense_embs.{tag}.{param_tag}.{sig}.npy")

        if os.path.exists(self._emb_path):
            self.doc_embs = np.load(self._emb_path, allow_pickle=False)
        else:
            self.doc_embs = self.ctx_encoder.encode(self.docs)
            with open(self._emb_path, "wb") as f:
                np.save(f, self.doc_embs, allow_pickle=False)

        self.doc_embs = np.ascontiguousarray(self.doc_embs, dtype=np.float32)
        if self.doc_embs.ndim != 2 or self.doc_embs.shape[0] != len(self.docs):
            raise ValueError(
                f"Bad doc embedding matrix shape: {self.doc_embs.shape} vs n_docs={len(self.docs)}"
            )

        self._doc_embs_t: Optional[torch.Tensor] = None
        if self.use_gpu_search:
            dev = get_default_device()
            dev_t = dev if isinstance(dev, torch.device) else torch.device(str(dev).split()[0])
            if dev_t.type in {"cuda", "mps"}:
                t = torch.from_numpy(self.doc_embs).to(dev_t)
                t = t.float() if self.doc_embs_dtype == "fp32" else t.half()
                self._doc_embs_t = t.contiguous()
            else:
                self.use_gpu_search = False

    def _search_numpy(self, q: np.ndarray, top_k: int) -> Tuple[np.ndarray, np.ndarray]:
        scores = q @ self.doc_embs.T
        k = min(int(top_k), scores.shape[1])
        if k <= 0:
            return np.zeros((0,), dtype=int), np.zeros((0,), dtype="float32")
        idx = np.argpartition(-scores[0], kth=k - 1)[:k]
        idx = idx[np.argsort(-scores[0][idx])]
        return idx.astype(int), scores[0][idx].astype("float32")

    @torch.inference_mode()
    def _search_gpu(self, q: np.ndarray, top_k: int) -> Tuple[np.ndarray, np.ndarray]:
        if self._doc_embs_t is None:
            return self._search_numpy(q, top_k)
        k = int(top_k)
        if k <= 0:
            return np.zeros((0,), dtype=int), np.zeros((0,), dtype="float32")
        q_t = torch.from_numpy(q).to(device=self._doc_embs_t.device, dtype=self._doc_embs_t.dtype)
        scores = torch.matmul(self._doc_embs_t, q_t.squeeze(0))
        k_eff = min(k, scores.numel())
        vals, idx = torch.topk(scores, k=k_eff, largest=True)
        return idx.detach().cpu().numpy().astype(int), vals.detach().cpu().numpy().astype("float32")

    def retrieve(self, query: str, top_k: int = 5) -> List[Document]:
        q = self.query_encoder.encode([query])
        if self.use_gpu_search:
            idx, sc = self._search_gpu(q, top_k=top_k)
        else:
            idx, sc = self._search_numpy(q, top_k=top_k)
        return [Document(id=str(int(i)), text=self.docs[int(i)], score=float(s)) for i, s in zip(idx.tolist(), sc.tolist())]


@dataclass
class ShardedDenseBiEncoderAdapter(Retriever):
    corpus_path: str
    query_encoder: HFEncoder
    ctx_encoder: HFEncoder
    cache_dir: str = "data/corpus"
    shard_size: int = 100_000
    search_batch_docs: int = 200_000
    store_dtype: StoreDType = "fp16"
    search_device: SearchDevice = "auto"
    log_every_shards: int = 20

    def __post_init__(self) -> None:
        if self.shard_size <= 0:
            raise ValueError("shard_size must be > 0")
        if self.search_batch_docs <= 0:
            raise ValueError("search_batch_docs must be > 0")
        if self.store_dtype not in {"fp32", "fp16"}:
            raise ValueError("store_dtype must be 'fp32' or 'fp16'")

        os.makedirs(self.cache_dir, exist_ok=True)
        corpus_sig = _corpus_sig_from_file(self.corpus_path, self.cache_dir)
        tag = self.ctx_encoder.model_name.replace("/", "_")
        param_tag = (
            f"ml{self.ctx_encoder.max_length}_"
            f"norm{int(self.ctx_encoder.normalize)}_"
            f"pool{self.ctx_encoder.pool}_"
            f"dtype{self.store_dtype}_"
            f"shard{self.shard_size}"
        )
        self.index_dir = os.path.join(self.cache_dir, f"dense_sharded.{tag}.{param_tag}.{corpus_sig}")
        self.offsets_path = os.path.join(self.index_dir, "line_offsets.npy")
        self.meta_path = os.path.join(self.index_dir, "meta.json")
        self.lock_path = os.path.join(self.index_dir, ".build.lock")

        with _FileLock(self.lock_path):
            os.makedirs(self.index_dir, exist_ok=True)
            self._ensure_offsets()
            self.offsets = np.load(self.offsets_path, mmap_mode="r", allow_pickle=False)
            self.n_docs = int(self.offsets.shape[0])
            self.n_shards = (self.n_docs + self.shard_size - 1) // self.shard_size
            self._ensure_shards()
            self._ensure_meta(corpus_sig)

        self.offsets = np.load(self.offsets_path, mmap_mode="r", allow_pickle=False)
        self.n_docs = int(self.offsets.shape[0])
        self.n_shards = (self.n_docs + self.shard_size - 1) // self.shard_size
        self._device = self._resolve_search_device(self.search_device)

        self._shards: List[np.ndarray] = [
            np.load(self._shard_path(i), mmap_mode="r", allow_pickle=False)
            for i in range(self.n_shards)
        ]

        logger.info(
            "[dense_adapters] ready sharded dense index | corpus=%s n_docs=%d n_shards=%d search_device=%s",
            self.corpus_path,
            self.n_docs,
            self.n_shards,
            self._device,
        )

    def _resolve_search_device(self, search_device: SearchDevice) -> torch.device:
        if search_device == "auto":
            dev = get_default_device()
        else:
            dev = torch.device(search_device)
        if dev.type not in {"cuda", "mps", "cpu"}:
            return torch.device("cpu")
        return dev

    def _ensure_offsets(self) -> None:
        if os.path.exists(self.offsets_path):
            return

        logger.info("[dense_adapters] building line offsets for %s", self.corpus_path)
        t0 = time.time()
        offs = array("Q")
        n_lines = 0
        n_docs = 0
        with open(self.corpus_path, "rb") as f:
            while True:
                pos = f.tell()
                line = f.readline()
                if not line:
                    break
                n_lines += 1
                txt = line.decode("utf-8", errors="ignore").strip()
                if txt:
                    offs.append(pos)
                    n_docs += 1
                if n_lines % 1_000_000 == 0:
                    logger.info(
                        "[dense_adapters] offsets progress lines=%d kept_docs=%d elapsed=%.1fs",
                        n_lines,
                        n_docs,
                        time.time() - t0,
                    )

        arr_u64 = np.frombuffer(offs, dtype=np.uint64).copy()
        arr_i64 = arr_u64.astype(np.int64, copy=False)
        tmp = self.offsets_path + ".tmp"
        with open(tmp, "wb") as f:
            np.save(f, arr_i64, allow_pickle=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, self.offsets_path)
        logger.info(
            "[dense_adapters] wrote offsets | docs=%d path=%s total_time=%.1fs",
            int(arr_i64.shape[0]),
            self.offsets_path,
            time.time() - t0,
        )

    def _shard_path(self, shard_id: int) -> str:
        return os.path.join(self.index_dir, f"shard_{shard_id:06d}.npy")

    def _ensure_shards(self) -> None:
        offsets = np.load(self.offsets_path, mmap_mode="r", allow_pickle=False)
        n_docs = int(offsets.shape[0])
        n_shards = (n_docs + self.shard_size - 1) // self.shard_size
        logger.info("[dense_adapters] ensuring dense shards | docs=%d shards=%d", n_docs, n_shards)

        shard_ranges = list(_iter_ranges(n_docs, self.shard_size))
        n_ready = 0
        for shard_id, (start, end) in enumerate(shard_ranges):
            path = self._shard_path(shard_id)
            if os.path.exists(path):
                try:
                    arr = np.load(path, mmap_mode="r", allow_pickle=False)
                    if arr.ndim == 2 and int(arr.shape[0]) == (end - start):
                        n_ready += 1
                except Exception:
                    pass

        progress = tqdm(
            total=n_shards,
            initial=n_ready,
            desc="Building DPR shards",
            unit="shard",
            dynamic_ncols=True,
        )
        try:
            for shard_id, (start, end) in enumerate(shard_ranges):
                path = self._shard_path(shard_id)
                if os.path.exists(path):
                    try:
                        arr = np.load(path, mmap_mode="r", allow_pickle=False)
                        if arr.ndim == 2 and int(arr.shape[0]) == (end - start):
                            continue
                    except Exception:
                        pass
                    logger.warning("[dense_adapters] rebuilding corrupt/incomplete shard %s", path)

                t0 = time.time()
                docs = _read_docs_slice(self.corpus_path, offsets, start, end)
                embs = self.ctx_encoder.encode(docs)
                store = embs.astype(_dtype_to_numpy(self.store_dtype), copy=False)
                tmp = path + ".tmp"
                with open(tmp, "wb") as f:
                    np.save(f, store, allow_pickle=False)
                    f.flush()
                    os.fsync(f.fileno())
                os.replace(tmp, path)
                shard_time = time.time() - t0
                progress.update(1)
                progress.set_postfix(
                    shard=shard_id,
                    docs=f"{start}:{end}",
                    secs=f"{shard_time:.1f}",
                )
                logger.info(
                    "[dense_adapters] wrote shard=%d docs=[%d,%d) shape=%s dtype=%s time=%.1fs",
                    shard_id,
                    start,
                    end,
                    tuple(store.shape),
                    str(store.dtype),
                    shard_time,
                )
        finally:
            progress.close()

    def _ensure_meta(self, corpus_sig: str) -> None:
        if os.path.exists(self.meta_path):
            return
        meta = {
            "corpus_path": os.path.abspath(self.corpus_path),
            "corpus_sig": corpus_sig,
            "n_docs": int(self.n_docs),
            "n_shards": int(self.n_shards),
            "shard_size": int(self.shard_size),
            "store_dtype": self.store_dtype,
            "query_encoder": self.query_encoder.model_name,
            "ctx_encoder": self.ctx_encoder.model_name,
            "normalize": bool(self.ctx_encoder.normalize),
            "pool": self.ctx_encoder.pool,
            "ctx_max_length": int(self.ctx_encoder.max_length),
        }
        _atomic_json_dump(self.meta_path, meta)

    def _search_block_numpy(self, block: np.ndarray, q_vec: np.ndarray, top_k: int) -> Tuple[np.ndarray, np.ndarray]:
        block32 = np.asarray(block, dtype=np.float32)
        scores = block32 @ q_vec
        if scores.ndim != 1:
            scores = scores.reshape(-1)
        k_eff = min(int(top_k), int(scores.shape[0]))
        if k_eff <= 0:
            return np.zeros((0,), dtype=np.int64), np.zeros((0,), dtype=np.float32)
        idx = np.argpartition(-scores, kth=k_eff - 1)[:k_eff]
        idx = idx[np.argsort(-scores[idx])]
        return idx.astype(np.int64), scores[idx].astype(np.float32, copy=False)

    @torch.inference_mode()
    def _search_block_torch(
        self,
        block: np.ndarray,
        q_t: torch.Tensor,
        top_k: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        block = np.asarray(block)
        if (not block.flags.c_contiguous) or (not block.flags.writeable):
            block = np.array(block, copy=True, order="C")
        block_t = torch.from_numpy(block).to(device=q_t.device, dtype=torch.float32)
        scores = torch.matmul(block_t, q_t)
        k_eff = min(int(top_k), int(scores.numel()))
        if k_eff <= 0:
            return np.zeros((0,), dtype=np.int64), np.zeros((0,), dtype=np.float32)
        vals, idx = torch.topk(scores, k=k_eff, largest=True)
        return idx.detach().cpu().numpy().astype(np.int64), vals.detach().cpu().numpy().astype(np.float32)

    def retrieve(self, query: str, top_k: int = 5) -> List[Document]:
        q = self.query_encoder.encode([query])
        if q.ndim != 2 or q.shape[0] != 1:
            raise ValueError(f"Unexpected query embedding shape: {q.shape}")
        q_vec = np.ascontiguousarray(q.reshape(-1).astype(np.float32, copy=False))

        use_torch = self._device.type in {"cuda", "mps"}
        q_t: Optional[torch.Tensor] = None
        if use_torch:
            q_t = torch.from_numpy(q_vec).to(device=self._device, dtype=torch.float32)

        best_idx = np.zeros((0,), dtype=np.int64)
        best_scores = np.zeros((0,), dtype=np.float32)

        for shard_id, shard in enumerate(self._shards):
            shard_base = shard_id * self.shard_size

            if self.log_every_shards > 0 and (
                shard_id == 0
                or (shard_id + 1) % self.log_every_shards == 0
                or (shard_id + 1) == self.n_shards
            ):
                logger.info(
                    "[dense_adapters] query scan progress shard=%d/%d query=%r",
                    shard_id + 1,
                    self.n_shards,
                    query[:80],
                )

            for b_start, b_end in _iter_ranges(int(shard.shape[0]), self.search_batch_docs):
                block = shard[b_start:b_end]
                if use_torch and q_t is not None:
                    local_idx, local_scores = self._search_block_torch(block, q_t, top_k)
                else:
                    local_idx, local_scores = self._search_block_numpy(block, q_vec, top_k)

                global_idx = local_idx + shard_base + b_start
                best_idx, best_scores = _merge_topk(best_idx, best_scores, global_idx, local_scores, top_k)

        if best_scores.size == 0:
            return []

        order = np.argsort(-best_scores)
        best_idx = best_idx[order]
        best_scores = best_scores[order]
        docs = _read_docs_by_indices(self.corpus_path, self.offsets, best_idx.tolist())

        return [
            Document(id=str(int(i)), text=txt, score=float(s))
            for i, txt, s in zip(best_idx.tolist(), docs, best_scores.tolist())
        ]


def make_dpr_retriever(
    docs: Sequence[str],
    *,
    cache_dir: str = "data/corpus",
    batch_size: int = 16,
) -> DenseBiEncoderAdapter:
    q = HFEncoder(
        "facebook/dpr-question_encoder-single-nq-base",
        max_length=64,
        batch_size=batch_size,
        normalize=False,
        pool="dpr_pooler",
    )
    c = HFEncoder(
        "facebook/dpr-ctx_encoder-single-nq-base",
        max_length=256,
        batch_size=batch_size,
        normalize=False,
        pool="dpr_pooler",
    )
    return DenseBiEncoderAdapter(docs=docs, query_encoder=q, ctx_encoder=c, cache_dir=cache_dir)


def make_dpr_retriever_from_corpus(
    corpus_path: str,
    *,
    cache_dir: str = "data/corpus",
    batch_size: int = 16,
    shard_size: int = 100_000,
    search_batch_docs: int = 200_000,
    store_dtype: StoreDType = "fp16",
    search_device: SearchDevice = "auto",
    log_every_shards: int = 20,
) -> ShardedDenseBiEncoderAdapter:
    q = HFEncoder(
        "facebook/dpr-question_encoder-single-nq-base",
        max_length=64,
        batch_size=batch_size,
        normalize=False,
        pool="dpr_pooler",
    )
    c = HFEncoder(
        "facebook/dpr-ctx_encoder-single-nq-base",
        max_length=256,
        batch_size=batch_size,
        normalize=False,
        pool="dpr_pooler",
    )
    return ShardedDenseBiEncoderAdapter(
        corpus_path=corpus_path,
        query_encoder=q,
        ctx_encoder=c,
        cache_dir=cache_dir,
        shard_size=shard_size,
        search_batch_docs=search_batch_docs,
        store_dtype=store_dtype,
        search_device=search_device,
        log_every_shards=log_every_shards,
    )


def make_dpr_cosine_retriever(
    docs: Sequence[str],
    *,
    cache_dir: str = "data/corpus",
    batch_size: int = 16,
) -> DenseBiEncoderAdapter:
    q = HFEncoder(
        "facebook/dpr-question_encoder-single-nq-base",
        max_length=64,
        batch_size=batch_size,
        normalize=True,
        pool="dpr_pooler",
    )
    c = HFEncoder(
        "facebook/dpr-ctx_encoder-single-nq-base",
        max_length=256,
        batch_size=batch_size,
        normalize=True,
        pool="dpr_pooler",
    )
    return DenseBiEncoderAdapter(docs=docs, query_encoder=q, ctx_encoder=c, cache_dir=cache_dir)
