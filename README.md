# UR-RAG: Risk-Controlled Multi-Tier RAG

UR-RAG is a controller for retrieval-augmented generation systems. Given a
query, it decides whether to ship a cheap answer, escalate to a stronger tier,
or abstain. The decision uses four risk signals:

- retrieval decisiveness
- semantic entropy
- semantic-cluster agreement
- predicted-answer support

The controller is calibrated offline with conformal risk control and served
online from two policy JSON files: one for the cheap tier and one for the
expensive tier.

This repository is a public code release for the paper. It contains the core
library, runnable calibration/inference scripts, examples, tests, and public
pipeline docs. Large data, experiment directories, logs, figures, posthoc
comparison outputs, and audit artifacts are intentionally not included.

## Install

Python 3.9 or newer is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[offline]"
pip install -e ".[dev]"
```

Optional extras:

```bash
pip install -e ".[openai]"    # OpenAI-backed generation
pip install -e ".[pyserini]"  # Lucene BM25 retrieval through Pyserini
```

The `pyserini` extra uses Lucene, which runs on the JVM. It additionally
requires a Java JDK (11 or newer; JDK 21 recommended) with `JAVA_HOME` set on
your system. None of the other extras need Java.

## Quick Check

Run the self-contained smoke test:

```bash
pytest -q tests
```

The smoke test does not require paper artifacts, corpora, model downloads, or
API keys.

## Repository Layout

```text
ur_rag/                core controller, calibration helpers, retrievers
semantic_uncertainty/  semantic-uncertainty utilities used by the pipeline
scripts/online/        corpus builders, inference entrypoints, batch eval
scripts/offline/       data shaping, collection, calibration, evaluation
configs/datasets/      example dataset configs
examples/              minimal backend example
tests/                 smoke tests
PIPELINE.md            public execution map
```

The full paper-scale comparison layer is separate from this release. In
particular, this branch does not include `results/`, `experiments/`, `data/`,
`logs/`, `backup_audit_nq_swap/`, audit scripts, or posthoc comparison scripts.

## Online Inference

At serving time, UR-RAG loads two calibrated policy files:

```text
cheap_crag_unified.json
exp_crag_unified.json
```

You can plug in your own cheap and expensive RAG backends. A backend returns a
`RAGResult` containing the answer, retrieved documents, retrieval score,
semantic entropy, and optional samples.

```python
from ur_rag.rag_types import Document, RAGResult


class MyBackend:
    def run(self, query: str) -> RAGResult:
        docs = [Document(id="d1", text="George Orwell wrote 1984.", score=0.82)]
        return RAGResult(
            query=query,
            answer="George Orwell",
            documents=docs,
            retrieval_score=0.82,
            semantic_entropy=0.19,
            samples=["George Orwell"] * 4,
            timings={},
            meta={},
        )


def create_backend():
    return MyBackend()
```

Then run:

```bash
ur_rag \
  --cheap_policy path/to/cheap_crag_unified.json \
  --exp_policy path/to/exp_crag_unified.json \
  --cheap_backend examples.my_backend:create_backend \
  --exp_backend examples.my_backend:create_backend \
  --pretty "Who wrote 1984?"
```

For a bundled reference path with local corpus files, see:

```bash
python scripts/online/inference_entrypoint.py --help
```

## Offline Calibration

The basic public pipeline for one cell is:

1. Build or provide a retrieval corpus.
2. Convert QA data to JSONL with `scripts/offline/hf_to_jsonl.py`.
3. Collect CRC-ready feature pickles with
   `scripts/offline/collect_crc_ready_rag.py`.
4. Split into calibration and validation sets with
   `scripts/offline/split_crc_ready_rag.py`.
5. Calibrate cheap and expensive policies with
   `scripts/offline/calibrate_crag_unified.py`.
6. Evaluate the two-tier policy with `scripts/offline/eval_policy.py`.

The deployable output is:

```text
cheap_crag_unified.json
exp_crag_unified.json
```

These two files are the only artifacts needed by the online controller.

## Data and Artifacts

This branch is intentionally code-focused. Generated artifacts are ignored by
default:

```text
data/
experiments/
results/
logs/
*.pkl
*.log
```

Use the scripts in this repository to regenerate local artifacts for your own
datasets. Paper-scale experiment outputs and comparison tables should be kept in
a separate artifact store or private analysis repository.

## Citation

If you use this code academically, please cite the associated UR-RAG paper.

## License

MIT. See `LICENSE`.
