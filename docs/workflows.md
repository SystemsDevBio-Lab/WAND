# Advanced workflows and configuration

This guide covers specialized workflows beyond single-species training and inference (see [README.md](../README.md) for installation and quickstart).

## Reference-based and downstream evaluation

`wand-evaluate` computes per-gene spatial Pearson correlation between Raw / WAND CP10K counts (normalized by original spot library sizes) and a spot-aligned single-cell reference, writing `metrics.csv`:

```bash
wand-evaluate --raw slide.h5ad --estimate outputs/inference/WAND.h5ad \
  --reference reference_aligned.h5ad --genes GeneA,GeneB,GeneC \
  --output-dir outputs/evaluation
```

Every reference spot ID (`obs_names`) must exist in both raw and estimated inputs. The defaults use `obs["reference_valid"]`, estimate layer `denoised_counts`, and reference layer `mean_count_per_cell`. Override these with `--valid-column`, `--estimate-layer`, and `--reference-layer`; `--no-valid-column` or `--valid-column ""` evaluates all reference spots. Use `--genes-file genes.txt` instead of `--genes` for one gene per line (blank lines and `#` comments are ignored). Build a registered reference with `wand.evaluation.aggregate_cells_to_spots`. The Python `evaluate_registered` API also accepts in-memory `AnnData` objects and `output_dir=None`.

Additional evaluation utilities are available in Python under `wand.evaluation`:

- `run_spatial_domain_eval`: Leiden spatial-domain clustering with ARI and Hungarian-matched per-region F1 (`LabelConfig(label_key)` infers non-missing regions automatically when `valid_labels` is omitted).
- `regional_log_contrast`: Regional log mean expression ratio (`ln((mean_A + eps) / (mean_B + eps))`).
- `anatomical_iou`: Spatial IoU between expressed spots and a reference anatomical mask.
- `chimeric_retention_summary`: Species-matched versus cross-species retention compared against uniform scaling (pass optional `background_mask` to include off-tissue spots in the uniform-scaling denominator).
- `region_auroc`, `add_module_score`, `calibrated_threshold_f1`: Individual-gene and gene-set tissue-region discrimination metrics.

## Joint human-mouse ortholog training

To train jointly across human and mouse slides, download the public Mouse Genome Informatics (MGI) `HOM_MouseHumanSequence.rpt` and HUGO Gene Nomenclature Committee (HGNC) `hgnc_complete_set.txt` tables, then build a shared strict 1-to-1 ortholog vocabulary (unmatched genes retain species-specific identities):

```bash
wand-ortholog-vocab --human-slides human.h5ad --mouse-slides mouse.h5ad \
  --mgi HOM_MouseHumanSequence.rpt --hgnc hgnc_complete_set.txt \
  --output ortholog_vocabulary.json

wand-train --input human.h5ad mouse.h5ad --vocabulary ortholog_vocabulary.json \
  --species human mouse --output-dir outputs/joint

wand-infer --input mouse.h5ad --checkpoint outputs/joint/model.pt \
  --species mouse --genes Slc17a7,Gad1 --output-dir outputs/mouse
```

## Adapting to another species with native gene symbols

To adapt an existing checkpoint to another species using its native gene symbols, pass `--adapt-vocabulary` (and optionally `--ortholog-map` to initialize native gene embeddings from mapped source orthologs):

```bash
wand-train --input species_slide.h5ad --init-checkpoint outputs/joint/model.pt \
  --adapt-vocabulary --ortholog-map native_to_human.tsv --source-species human \
  --domain-column louvain --epochs 3 --lr 1e-5 --output-dir outputs/species_fit
```

- `--ortholog-map` accepts a two-column CSV/TSV (`native_gene`, `source_gene`) or a JSON object (`{native_gene: source_gene}`).
- Backbone and prediction-head weights are retained from the source checkpoint; each native gene embedding is initialized from its mapped ortholog, falling back to a direct symbol match and then to the source unknown-gene embedding.
- `--source-species` (`human` or `mouse`) is required only when adapting from an `ortholog_index` checkpoint.
- The resulting `outputs/species_fit/model.pt` is a standard portable checkpoint usable directly with `wand-infer` without `--species`.

## Configuration and runtime options

Recommended single-slide defaults live in `configs/train.json` and `configs/inference.json` (passable via `--config`; explicit CLI flags or Python keyword arguments override JSON values) and are backed by dataclasses in `wand/config.py`. For large-scale multi-slide pretraining matching the manuscript (`Supplemental Table S5`: `batch_size=5120`, `block_size=80`, `n_permutations=1000`, `n_bootstrap=1000`, `min_lcf=0.50`), pass `--config configs/paper_pretrain.json` (and supply precomputed BANKSY 1.6.0 domain partitions via `--domain-column` when reproducing the Visium pretraining corpus).

- **Package defaults vs. manuscript pretraining**: Package defaults (`configs/train.json` and `wand/config.py`) target fast single-slide or modest-GPU runs with pure-Python multi-scale spatial domains (`batch_size=256`, `block_size=32`, `n_permutations=200`, `n_bootstrap=200`, `min_lcf=0.35`). Both configurations share 20 epochs, AdamW (`lr=5e-5`, `weight_decay=1e-4`), cosine decay, gradient norm clipping at `1.0`, CUDA AMP (`--no-amp` to disable), and per-epoch context gene resampling (retaining the top 16 ranked context genes per role and sampling 16 from ranks 17-64; disable with `--no-context-resampling`).
- **Spatial domains**: Without `--domain-column`, training uses `--domain-method multiscale_kmeans` and domain counts `6,8,10,12,15,18`. Select `banksy_kmeans` (spatial neighbor means and azimuthal gradients), `spatial_ward` (spatially connected Ward clustering), or `spatial_leiden`. Set a single count with `--domain-k 8` or multiple counts with `--domain-k 6,8,10`. `banksy_kmeans` accepts `--banksy-lambda 0.8` between 0 and 1. These built-in BANKSY-style features are separate from the external BANKSY package used for manuscript pretraining.
- **Leiden resolutions**: `--domain-method spatial_leiden --domain-resolution 0.6` selects one partition; `--domain-resolution 0.3,0.6,1.0` keeps all three partitions. Resolutions replace target-K search. Leiden requires optional `python-igraph` and `leidenalg`, available through `pip install -e ".[clustering]"`; it does not require Scanpy.
- **External domains**: Pass one or more `adata.obs` columns with `--domain-column domains` or `--domain-column coarse,fine other`. Only spots with non-missing, non-blank values in every column are used; every column must retain at least two domains. External columns cannot be combined with built-in clustering flags.
- **Gene symbols**: Training and inference accept `--symbol-column gene_symbol` when gene symbols are stored in `adata.var` rather than `var_names`. Inference applies it to targets, context features (including `--context-input`), and export; `--all-genes` selects that column's symbols. Duplicate canonical names use the first occurrence and produce a warning.
- **Device & threading**: `--device` defaults to `auto` (CUDA when available, otherwise CPU; use `--device cpu` to force CPU) and `--threads` optionally limits PyTorch CPU threads.
- **Inspecting context genes**: `wand-infer` supports `--save-context-map contexts.csv` to export automatically selected Correlation/Contrast genes and `--context-map contexts.csv` to reuse a precomputed map.
- **End-to-end Visium example**: `python examples/workflow_visium.py --input slide.h5ad --genes GeneA,GeneB --output-dir outputs/visium` runs training (or loads `--checkpoint`), denoising, and optional spatial plotting (`--plot-gene`) or domain evaluation (`--label-key`).
