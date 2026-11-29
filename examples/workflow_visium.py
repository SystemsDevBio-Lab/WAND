"""Train or load WAND, denoise a Visium slide, and optionally plot or evaluate it."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Sequence

import anndata as ad

from wand import WANDPredictor, train_from_anndata
from wand.evaluation import GenePolicy, LabelConfig, LeidenConfig, MethodSpec, run_spatial_domain_eval


def run_workflow(
    adata: ad.AnnData, *, output_dir: str | Path, checkpoint: str | Path | None = None,
    genes: Sequence[str] | None = None, genes_file: str | Path | None = None,
    plot_gene: str | None = None, label_key: str | None = None,
    target_clusters: int | None = None, train_options: dict[str, Any] | None = None,
) -> Path:
    """Save WAND counts, training if needed; optionally compare spatial plots and domains.

    Pass raw counts in ``adata.X`` and coordinates in ``adata.obsm['spatial']``.
    ``train_options`` forwards optional configuration overrides to training.
    """
    if genes_file is not None:
        genes = [
            line.strip()
            for line in Path(genes_file).read_text(encoding="utf-8-sig").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        ]
    targets = list(adata.var_names if genes is None else genes)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    if checkpoint is None:
        checkpoint = train_from_anndata(
            [adata], output / "training", genes=targets, **(train_options or {})
        )["checkpoint"]
    adjusted, _ = WANDPredictor(checkpoint=checkpoint).denoise_adata(adata, genes=targets)
    path = output / "WAND.h5ad"
    adjusted.write_h5ad(path)
    if label_key is not None:
        labels = tuple(adata.obs[label_key].dropna().astype(str).unique())
        run_spatial_domain_eval(
            {"Raw": MethodSpec(adata), "WAND": MethodSpec(adjusted, "denoised_counts")},
            LabelConfig(label_key, labels), GenePolicy(),
            LeidenConfig(target_clusters=target_clusters, sweep=target_clusters is not None),
            output_dir=output / "evaluation",
        )
    if plot_gene is not None:
        import matplotlib.pyplot as plt
        import scanpy as sc

        figure, axes = plt.subplots(1, 2, figsize=(10, 5))
        try:
            for axis, layer, title in zip(axes, ("raw_counts", "denoised_counts"), ("Raw", "WAND")):
                spot_size = None if adjusted.uns.get("spatial") else 1.0
                sc.pl.spatial(adjusted, color=plot_gene, layer=layer, ax=axis,
                              title=title, spot_size=spot_size, show=False)
            figure.savefig(output / "spatial_comparison.png", dpi=200, bbox_inches="tight")
        finally:
            plt.close(figure)
    return path


def main(argv: Sequence[str] | None = None) -> int:
    """Run the workflow on an AnnData file or optional Scanpy Space Ranger input."""
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", type=Path, help="Raw spatial AnnData file.")
    source.add_argument("--spaceranger", type=Path, help="Space Ranger outs directory (requires Scanpy).")
    parser.add_argument("--checkpoint", type=Path)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--genes", help="Comma-separated target gene symbols; defaults to all genes.")
    selection.add_argument("--genes-file", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--plot-gene")
    parser.add_argument("--label-key")
    parser.add_argument("--target-clusters", type=int)
    args = parser.parse_args(argv)
    if args.input is not None:
        adata = ad.read_h5ad(args.input)
    else:
        import scanpy as sc

        adata = sc.read_visium(args.spaceranger)
        adata.var_names_make_unique()
    genes = [g.strip() for g in args.genes.split(",") if g.strip()] if args.genes is not None else None
    print(run_workflow(adata, output_dir=args.output_dir, checkpoint=args.checkpoint, genes=genes,
                       genes_file=args.genes_file, plot_gene=args.plot_gene,
                       label_key=args.label_key, target_clusters=args.target_clusters))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
