<p align="center">
  <img alt="WAND" src="assets/wand_logo.png" width="420">
</p>

<p align="center">
  <strong>WAND:</strong> Weakly supervised And Niche-informed Denoiser for digital <em>in situ</em> reconstruction in spatial transcriptomics
</p>

## Introduction

Sequencing-based spatial transcriptomics platforms (such as Visium and Stereo-seq) enable transcriptome-wide profiling across tissue sections. However, RNA diffusion during tissue permeabilization introduces misplaced signals that distort spatial expression patterns and obscure anatomical boundaries. To address this, we developed **WAND**, which uses only raw expression counts and spatial coordinates to integrate data-driven spatial weak supervision with multiscale, multigene niche context, selectively attenuating likely misplaced signals while preserving locally supported expression without inflating counts or smoothing across spots.

## Overview

<p align="center">
  <img alt="WAND framework overview" src="assets/overview.png" width="900">
</p>

## Installation

Requires Python 3.10+ on Linux or macOS. CPU execution is supported for demos and small datasets; an NVIDIA CUDA GPU is recommended for whole-slide inference and training.

```bash
git clone https://github.com/SystemsDevBio-Lab/WAND.git
cd WAND
pip install -e .

# Optional: enable Leiden spatial-domain clustering evaluation
pip install -e ".[clustering]"
```

For CUDA GPU acceleration, install the PyTorch build matching your system CUDA version first (see [pytorch.org](https://pytorch.org/get-started/locally/)), then run `pip install -e .`. A pinned Python 3.10 reference environment is also provided in `requirements.txt`.

## Quickstart

Run the self-contained synthetic demo or test suite to verify the installation:

```bash
python examples/run_demo.py --output outputs/demo
python -m unittest discover -s tests -v
```

## Input data

WAND expects an `AnnData` (`.h5ad`) object containing:

1. **Raw, nonnegative counts** in `adata.X` or a named layer (`--matrix-layer`; do not pass log-normalized or scaled matrices).
2. **Spatial coordinates** in `adata.obsm["spatial"]` with shape `(n_spots, 2)`.
3. **Consistent gene names or symbols** in `adata.var_names` (for example, `Slc17a7` or `SNAP25`).

To convert a 10x Space Ranger directory into `.h5ad` (requires `scanpy`, e.g. `pip install -e ".[clustering]"`):

```python
import scanpy as sc

adata = sc.read_visium("/path/to/spaceranger/outs")
adata.var_names_make_unique()
adata.write_h5ad("slide.h5ad")
```

## Usage

Train WAND on one or more raw slides with `wand-train` to produce `model.pt`, then denoise target genes with `wand-infer`. To adapt an existing checkpoint to a new target slide (**Fit**), pass `--init-checkpoint` with a shorter adaptation schedule (for example, `--epochs 3 --lr 1e-5`).

### Command line

Installing the package provides `wand-train`, `wand-infer`, `wand-evaluate`, and `wand-ortholog-vocab` (thin wrappers also live in `scripts/`; run `<command> --help` for all options):

```bash
# 1. Train on one or more raw slides
wand-train --input slide.h5ad --output-dir outputs/trained

# 2. Optional: adapt an existing checkpoint to a target slide (Fit)
wand-train --input target_slide.h5ad \
  --init-checkpoint outputs/trained/model.pt --epochs 3 --lr 1e-5 \
  --output-dir outputs/fit

# 3. Denoise target genes
wand-infer --input slide.h5ad \
  --checkpoint outputs/trained/model.pt --genes GeneA,GeneB,GeneC \
  --output-dir outputs/inference
```

- **Target & context genes**: Choose target genes to denoise with `--genes`, `--genes-file`, or `--all-genes`. For each target gene, `wand-infer` automatically selects up to 32 **Correlation** and 32 **Contrast** context genes from the slide (pass `--species human|mouse` for ortholog vocabularies, and `--vocabulary` if stored separately from the checkpoint).
- **Output format**: `WAND.h5ad` keeps original counts in `X` and `layers["raw_counts"]`, and writes denoised counts to `layers["denoised_counts"]`. Pass `layer="denoised_counts"` for downstream Scanpy analysis or plotting (for example, `sc.pl.spatial(adata, color="GeneA", layer="denoised_counts")`).

### Python API

```python
import anndata as ad
from wand import TrainConfig, WANDPredictor, train_from_anndata

adata = ad.read_h5ad("slide.h5ad")

# 1. Train from raw counts (pass init_checkpoint="outputs/trained/model.pt" for Fit adaptation)
summary = train_from_anndata(
    [adata],
    output_dir="outputs/trained",
    train_config=TrainConfig(epochs=20, learning_rate=5e-5),
)

# 2. Inference
predictor = WANDPredictor(checkpoint=summary["checkpoint"])
adjusted_adata, scores = predictor.denoise_adata(
    adata, genes=["GeneA", "GeneB", "GeneC"]
)
denoised_counts = adjusted_adata.layers["denoised_counts"]
```

For evaluation, cross-species workflows, and configuration options, see [docs/workflows.md](docs/workflows.md).

## Benchmark datasets

All evaluations use publicly available spatial transcriptomics and reference datasets:

| Dataset | Platform / Reference | Source & Access |
| :--- | :--- | :--- |
| Human DLPFC (Maynard et al., 2021) | 10x Visium | [spatialLIBD](https://github.com/LieberInstitute/spatialLIBD) |
| Adult mouse brain (Lein et al., 2007; Yao et al., 2023) | 10x Visium, Allen ISH & MERFISH | [10x Genomics](https://www.10xgenomics.com/datasets/mouse-brain-section-coronal-1-standard-1-1-0), [GEO: GSE313896 (GSM9377350)](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE313896), [Allen ISH](https://mouse.brain-map.org/), [Allen Brain Cell Atlas](https://alleninstitute.github.io/abc_atlas_access/) |
| Human-mouse chimeric tissue (Ni et al., 2022) | 10x Visium | [GEO: GSE178221](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE178221) |
| Human embryo (Xu et al., 2023) | 10x Visium | [GEO: GSE157329](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE157329) ([*Nat Cell Biol*](https://doi.org/10.1038/s41556-023-01108-w)) |
| Human breast cancer (SEDR; Xu et al., 2024) | 10x Visium | [10x Genomics](https://www.10xgenomics.com/datasets/human-breast-cancer-block-a-section-1-1-standard-1-1-0), [SEDR analyses](https://github.com/JinmiaoChenLab/SEDR_analyses) |
| Human embryonic atlas (HESTA; Pan et al., 2026) | Stereo-seq | [GEO: GSE326326](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE326326), [HESTA](https://db.cngb.org/hesta/) ([STDS0000394](https://db.cngb.org/stomics/datasets/STDS0000394)) |
| Cross-species cardiac atlas, 11 species (Lian et al., 2026) | Stereo-seq / ST | [Heart Evolution Atlas](https://db.cngb.org/stomics/heart/) ([*Science*](https://doi.org/10.1126/science.adw0855), [EvoHeart](https://github.com/ouclian/EvoHeart)) |

## License and citation

Released under the [MIT License](LICENSE). See [CITATION.cff](CITATION.cff) for citation metadata.
