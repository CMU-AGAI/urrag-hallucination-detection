# Public Pipeline

This branch contains the code needed to understand and run UR-RAG on your own
data. It intentionally excludes the full paper-scale comparison layer and large
experiment artifacts.

## What UR-RAG Serves

At inference time, the controller loads two policy JSON files:

```text
cheap_crag_unified.json
exp_crag_unified.json
```

For each query:

1. Run the cheap backend and compute cheap-tier risk `u_1`.
2. If `u_1 <= tau_1`, ship the cheap answer.
3. Otherwise run the expensive backend and compute expensive-tier risk `u_2`.
4. If `u_2 <= tau_2`, ship the expensive answer.
5. Otherwise abstain.

## Offline Flow

```text
raw QA + retrieval corpus
        |
        v
scripts/offline/hf_to_jsonl.py
        |
        v
scripts/offline/collect_crc_ready_rag.py
        |
        v
scripts/offline/split_crc_ready_rag.py
        |
        v
scripts/offline/calibrate_crag_unified.py
        |
        v
cheap_crag_unified.json + exp_crag_unified.json
        |
        v
ur_rag CLI / scripts/online/inference_entrypoint.py
```

## Main Scripts

| Script | Purpose |
|---|---|
| `scripts/online/build_triviaqa_corpus.py` | build a TriviaQA retrieval corpus |
| `scripts/online/build_squad_corpus.py` | build a SQuAD retrieval corpus |
| `scripts/online/build_hotpotqa_corpus.py` | build a HotpotQA retrieval corpus |
| `scripts/online/build_nqopen_corpus.py` | build an NQ-open retrieval corpus |
| `scripts/online/download_wiki_dpr_passages.py` | export DPR Wikipedia passages |
| `scripts/offline/hf_to_jsonl.py` | normalize HuggingFace QA datasets |
| `scripts/offline/collect_crc_ready_rag.py` | collect per-example risk signals |
| `scripts/offline/split_crc_ready_rag.py` | create matched CAL/VAL splits |
| `scripts/offline/calibrate_crag_unified.py` | calibrate the unified UR-RAG policy |
| `scripts/offline/eval_policy.py` | evaluate a two-tier policy on VAL data |
| `scripts/online/inference_entrypoint.py` | run the reference online pipeline |
| `ur_rag` | installed CLI for custom backends |

Optional baseline scripts are also included:

| Script | Purpose |
|---|---|
| `scripts/offline/calibrate_crc_from_su.py` | retrieval + semantic-uncertainty baseline |
| `scripts/offline/calibrate_crc_retrieval_only.py` | retrieval-only baseline |
| `scripts/offline/calibrate_crc_se_only.py` | semantic-entropy-only baseline |
| `scripts/offline/eval_always_ship.py` | always-ship baseline |
| `scripts/offline/eval_se_gating_no_crc.py` | SE gating without CRC |
| `scripts/offline/retrieval_metrics.py` | retrieval diagnostic metrics |
| `scripts/offline/sweep_unified_hparams.py` | local unified-score hyperparameter sweep |

## Minimal Run Pattern

After collecting and splitting CRC-ready data, calibrate both tiers:

```bash
python scripts/offline/calibrate_crag_unified.py \
  --pkl path/to/cheap_rag_crc_cal.pkl \
  --out_policy path/to/cheap_crag_unified.json

python scripts/offline/calibrate_crag_unified.py \
  --pkl path/to/exp_rag_crc_cal.pkl \
  --out_policy path/to/exp_crag_unified.json
```

Evaluate the cascade:

```bash
python scripts/offline/eval_policy.py \
  --cheap_pkl path/to/cheap_rag_crc_val.pkl \
  --exp_pkl path/to/exp_rag_crc_val.pkl \
  --cheap_policy path/to/cheap_crag_unified.json \
  --exp_policy path/to/exp_crag_unified.json \
  --pretty
```

Serve with custom backends:

```bash
ur_rag \
  --cheap_policy path/to/cheap_crag_unified.json \
  --exp_policy path/to/exp_crag_unified.json \
  --cheap_backend examples.my_backend:create_backend \
  --exp_backend examples.my_backend:create_backend \
  --pretty "Who wrote 1984?"
```

## What Is Not In This Branch

The public branch does not include:

- paper-scale `experiments/`
- generated `results/`
- raw or processed `data/`
- logs and local model caches
- audit reports and audit helper scripts
- posthoc comparison scripts for paper tables and figures

Those artifacts should remain in a separate analysis repository or artifact
store. This branch is meant to be readable, installable, and runnable without
shipping the full internal comparison workspace.
