# Workflow diagrams

NeurIPS-friendly Mermaid sources for the five paper diagrams. Each `.mmd` file renders to SVG/PDF/PNG. For the paper, prefer **PDF** (vector); PNG is optional for slides or quick previews.

| File | Used as Figure | Subject |
|------|----------------|---------|
| `unified_score.mmd`     | unified-score block (Section 3) | `r`, `SE`, `p_max_cluster`, `pred_answer_support` → four risk channels → max-aggregated `u(x)` → threshold |
| `two_tier_policy.mmd`   | inference cascade (Section 3 / appendix) | cheap → expensive → abstain decision tree at serving time |
| `label_logic.mmd`       | proxy-label tree (Section 4) | how `(fail_ret, fail_gen, is_correct, fail_sys)` are produced inside `collect_crc_ready_rag.py` |
| `calibration_loop.mmd`  | per-tier CRC calibration loop (Section 4) | shared CAL/VAL split → Hoeffding-UCB on CAL → policy artifact → simulate on VAL |
| `offline_workflow.mmd`  | full offline pipeline (Section 4 / appendix) | **Journal-style** top-down pipeline (seven conceptual stages). Concrete script names (`collect_crc_ready_rag.py`, `split_crc_ready_rag.py`, `calibrate_crag_unified.py`, PKL/JSON paths) live in the main README and appendix text, not in the figure, so the figure stays readable at single-column width. |

## Rendering to PDF or SVG

Mermaid CLI is the simplest path:

```bash
# one-time install
npm install -g @mermaid-js/mermaid-cli

# render all five (transparent background, neutral theme = b&w-printable)
for f in images/workflow/*.mmd; do
  out="${f%.mmd}"
  mmdc -i "$f" -o "${out}.pdf" -b transparent -t neutral
  mmdc -i "$f" -o "${out}.svg" -b transparent -t neutral
  # PNG is raster: bump -w/-H and -s or it will look soft at full \linewidth
  mmdc -i "$f" -o "${out}.png" -b transparent -t neutral -w 2400 -H 1800 -s 2
done
```

If you prefer not to install Node, paste each file's contents into the live editor at <https://mermaid.live> and use *Actions → SVG* (vector) or *PNG* (raster). The live editor’s default PNG is often modest resolution; for a crisp PNG from the browser, export **SVG** and convert locally (e.g. Inkscape: *File → Export PNG*, set width to 2400–3600 px).

## Why PNG often looks bad

1. **Raster vs vector.** PNG stores pixels. When you `\includegraphics[width=\linewidth]{...}` in LaTeX, the figure is **scaled up**; if the image only has ~800 px width, edges and text look soft.
2. **`mmdc` defaults.** `@mermaid-js/mermaid-cli` defaults to **800×600** and **scale 1** (`mmdc -h`). That is fine for a web thumbnail, not for a full-column NeurIPS figure.
3. **Double rasterization.** Exporting PNG then embedding in a PDF is still a bitmap inside the PDF; zooming in the viewer shows the same pixel limits.

**Fix for papers:** use **`images/workflow/*.pdf`** from `mmdc` (vector). **Fix if you must use PNG:** increase canvas size and device scale (see below).

## High-resolution PNG (when you really need PNG)

Bump width/height and Puppeteer scale (higher `scale` = sharper text, larger file):

```bash
for f in images/workflow/*.mmd; do
  out="${f%.mmd}"
  mmdc -i "$f" -o "${out}.png" -b transparent -t neutral \
    -w 2400 -H 1800 -s 2
done
```

Tune `-w`/`-H` to roughly match your diagram’s aspect ratio (wider diagrams may need larger `-w`). If the chart is clipped, increase `-H` or remove `-H` and let height grow.

## LaTeX inclusion

```latex
\begin{figure}[t]
  \centering
  \includegraphics[width=0.95\linewidth]{images/workflow/offline_workflow.pdf}
  \caption{Full offline workflow: a single collection pass logs per-query
  retrieval/generation signals; the four channel weights
  $(\lambda_{\mathrm{ret}},\lambda_{\mathrm{se}},w_{\mathrm{agree}},w_{\mathrm{sup}})$
  are selected on CAL by U0, B1, or B2 (label-free); and
  \texttt{calibrate\_crag\_unified.py} fits the conformal threshold and writes
  the per-tier policy JSONs that the inference CLI loads.}
  \label{fig:offline_workflow}
\end{figure}
```

## Style notes (NeurIPS-friendly)

- `theme: neutral` keeps colors muted and reads correctly when printed in black-and-white.
- Color palette is borrowed from the IBM colorblind-safe set:
  - blue `#EAF1FB` for inputs / logged data
  - white `#FFFFFF` for plain procedure boxes
  - purple `#F2EAFB` for engines / unified-score / weight selection
  - amber `#FFF7E6` for policy artifacts / calibrated constants
  - green `#E6F4EA` for "ship" / report
  - red `#FBE9E9` for "abstain" / failure / dropped baselines
- Dashed strokes denote auxiliary / dropped paths (system errors, appendix-only baselines).
- Mermaid does not support real LaTeX in node text. Diagrams use **Unicode only** (`λ`, `τ`, `τ₁`, `u₁`, `≤`, `θ₁`, `·`, `→`, `∪`) so SVG/PDF render cleanly. **Do not use HTML entities** (`&#955;`, `&lambda;`, `&middot;`, `&nbsp;`) in `.mmd` files: many builds show the raw `&#…;` text instead of a glyph.
- In the paper, `τ` / `τ₁` are the same objects as `\tau^\star` / `\tau^\star_1` in equations (calibrated CRC threshold per tier).
