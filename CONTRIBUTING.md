# Contributing

## Scope

- **Library changes** (`ur_rag/`, `semantic_uncertainty/`): match existing style; keep dependencies aligned with `pyproject.toml`.
- **Scripts** (`scripts/`): prefer small, composable CLIs; document inputs/outputs in the module docstring.

## Checks (local)

```bash
pip install -e ".[dev]"
ruff check ur_rag scripts
pytest -q tests   # synthetic smoke tests for the unified controller
```

## Artifacts

Do not commit `experiments/`, `*.pkl`, raw corpora, or `results/**/*.html`. Regenerate HTML audits with the offline audit scripts if needed.
