"""Command-line entrypoints for WAND training, inference, and evaluation."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
import logging
from pathlib import Path
from typing import Sequence

import anndata as ad
import numpy as np
import torch

from . import __version__, inference
from .config import ContextConfig, InferenceConfig, LossConfig, ModelConfig, SupervisionConfig, TrainConfig
from .data import (
    build_ortholog_vocabulary, canonical_symbol, collect_species_genes,
    gene_names, matrix_from_layer, select_context_genes, write_ortholog_vocabulary,
)
from .evaluation.registered import evaluate_registered
from .inference import WANDPredictor, load_context_map
from .inference.predictor import _align_context_adata, _target_gene_totals, _validate_inference_matrix
from .train import train_from_anndata


def _configure_cli_logging() -> None:
    if not logging.getLogger().handlers:
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        )


def _target_genes(
    source: ad.AnnData,
    genes: Sequence[str] | None,
    genes_file: str | Path | None,
    all_genes: bool,
    symbol_column: str | None = None,
) -> list[str]:
    if sum((genes is not None, genes_file is not None, all_genes)) != 1:
        raise ValueError("Provide exactly one of `genes`, `genes_file`, or `all_genes`.")
    if all_genes:
        selected = gene_names(source, symbol_column=symbol_column)
    elif genes_file is not None:
        selected = [
            line.strip()
            for line in Path(genes_file).read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        ]
    else:
        selected = [str(gene).strip() for gene in genes or () if str(gene).strip()]
    if not selected:
        raise ValueError("At least one target gene is required.")
    return selected


def run_inference(
    *,
    input_path: str | Path,
    checkpoint: str | Path,
    genes: Sequence[str] | None = None,
    output_dir: str | Path,
    context_map: str | Path | None = None,
    slide_id: str | None = None,
    context_input: str | Path | None = None,
    matrix_layer: str | None = None,
    context_layer: str | None = None,
    vocabulary: str | Path | None = None,
    species: str | None = None,
    per_role: int | None = None,
    device: str | None = None,
    batch_size: int | None = None,
    threads: int | None = None,
    config: InferenceConfig | str | Path | None = None,
    genes_file: str | Path | None = None,
    all_genes: bool = False,
    save_context_map: str | Path | None = None,
    symbol_column: str | None = None,
) -> ad.AnnData:
    """Run WAND inference on `genes` and write `WAND.h5ad` and `scores.npz`.

    If `context_map` is omitted, dual-role (correlation / contrast) context genes are
    selected automatically from the spatial count matrix.
    """
    if isinstance(config, InferenceConfig):
        inference_config = config
    elif config is not None:
        inference_config = InferenceConfig.from_json(config)
    else:
        inference_config = InferenceConfig()
    if matrix_layer is None:
        matrix_layer = inference_config.matrix_layer
    if context_layer is None:
        context_layer = inference_config.context_layer
    device = inference_config.device if device is None else device
    batch_size = inference_config.batch_size if batch_size is None else batch_size
    if threads is None:
        threads = inference_config.threads
    if threads is not None:
        if threads < 1:
            raise ValueError("threads must be positive.")
        torch.set_num_threads(threads)

    output = Path(output_dir)
    predictor = WANDPredictor(
        checkpoint=checkpoint,
        vocabulary=vocabulary,
        species=species,
        device=device,
    )
    source = ad.read_h5ad(input_path)
    target_genes = _target_genes(source, genes, genes_file, all_genes, symbol_column=symbol_column)
    context_source = ad.read_h5ad(context_input) if context_input is not None else None
    if context_source is not None:
        context_source = _align_context_adata(source, context_source)
    effective_slide_id = slide_id if slide_id is not None else Path(input_path).stem

    contexts = None
    roles = None
    if context_map is not None:
        contexts, roles = load_context_map(context_map, effective_slide_id, target_genes)
    elif save_context_map is not None:
        feature_source = context_source if context_source is not None else source
        feature_layer = context_layer or matrix_layer
        _validate_inference_matrix(matrix_from_layer(source, matrix_layer), label="adata")
        _validate_inference_matrix(
            matrix_from_layer(feature_source, feature_layer), label="context_adata"
        )
        totals = _target_gene_totals(source, target_genes, matrix_layer, symbol_column=symbol_column)
        expressed = [gene for gene, total in zip(target_genes, totals) if total != 0.0]
        contexts, roles = {}, {}
        if expressed:
            contexts, roles = select_context_genes(
                feature_source, expressed, matrix_layer=feature_layer,
                per_role=per_role, config=inference_config.context,
                symbol_column=symbol_column,
            )
        for gene, total in zip(target_genes, totals):
            if total == 0.0:
                contexts[canonical_symbol(gene)] = ()
                roles[canonical_symbol(gene)] = ()

    generated, scores = predictor.denoise_adata(
        source,
        genes=target_genes,
        matrix_layer=matrix_layer,
        context_adata=context_source,
        context_layer=context_layer,
        contexts=contexts,
        roles=roles,
        per_role=per_role,
        batch_size=batch_size,
        context_config=inference_config.context,
        adjustment_config=inference_config.adjustment,
        symbol_column=symbol_column,
    )
    if save_context_map is not None:
        assert contexts is not None and roles is not None
        inference.save_context_map(save_context_map, effective_slide_id, contexts, roles)
    output.mkdir(parents=True, exist_ok=True)
    generated.write_h5ad(output / "WAND.h5ad", compression="gzip")
    np.savez_compressed(
        output / "scores.npz",
        C_exist=scores["C_exist"],
        C_local=scores["C_local"],
        C_meso=scores["C_meso"],
        P_hard_negative=scores["P_hard_negative"],
        P_negative=scores["P_negative"],
        uncertainty=scores["uncertainty"],
    )
    return generated


def infer_main(argv: Sequence[str] | None = None) -> None:
    """Parse inference options and export adjusted counts and model scores."""
    _configure_cli_logging()
    parser = argparse.ArgumentParser(description="Run WAND inference and export denoised counts.")
    parser.add_argument("-V", "--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("--input", required=True, type=Path, help="Input AnnData (.h5ad) with raw counts")
    parser.add_argument("--context-input", type=Path, help="Optional separate .h5ad for context niche features")
    parser.add_argument("--config", type=Path, help="Inference JSON config; explicit flags override it")
    parser.add_argument("--matrix-layer", default=None, help="Count matrix layer in input .h5ad (default: X)")
    parser.add_argument("--context-layer", default=None, help="Layer used for context features (default: matrix-layer)")
    parser.add_argument("--symbol-column", help="Optional adata.var column holding gene symbols")
    parser.add_argument("--checkpoint", required=True, type=Path, help="Trained WAND model.pt checkpoint")
    parser.add_argument("--vocabulary", type=Path, help="Optional gene_vocabulary.json if stored separately")
    parser.add_argument("--species", choices=("human", "mouse"), help="Species lookup for ortholog_index vocabularies")
    parser.add_argument(
        "--context-map",
        type=Path,
        default=None,
        help="Optional precomputed dual-role context CSV; omitted = select automatically",
    )
    parser.add_argument("--slide-id", default=None, help="Context-map slide ID; defaults to input stem")
    targets = parser.add_mutually_exclusive_group(required=True)
    targets.add_argument("--genes", help="Comma-separated target genes")
    targets.add_argument("--genes-file", type=Path, help="One gene per line; blank and # comment lines ignored")
    targets.add_argument("--all-genes", action="store_true", help="Infer every gene in input var_names")
    parser.add_argument("--save-context-map", type=Path, help="Save the selected correlation/contrast CSV")
    parser.add_argument("--per-role", default=None, type=int, help="Max context genes per role (default: 32)")
    parser.add_argument("--output-dir", required=True, type=Path, help="Directory for WAND.h5ad and scores.npz")
    parser.add_argument("--device", default=None, help="Execution device: auto, cpu, or cuda")
    parser.add_argument("--batch-size", default=None, type=int, help="Spot batch size for inference")
    parser.add_argument("--threads", default=None, type=int, help="PyTorch CPU thread count")
    args = parser.parse_args(argv)

    run_inference(
        input_path=args.input,
        context_input=args.context_input,
        matrix_layer=args.matrix_layer,
        context_layer=args.context_layer,
        symbol_column=args.symbol_column,
        checkpoint=args.checkpoint,
        vocabulary=args.vocabulary,
        species=args.species,
        context_map=args.context_map,
        slide_id=args.slide_id,
        genes=args.genes.split(",") if args.genes is not None else None,
        genes_file=args.genes_file,
        all_genes=args.all_genes,
        save_context_map=args.save_context_map,
        config=args.config if args.config is not None else InferenceConfig(),
        per_role=args.per_role,
        output_dir=args.output_dir,
        device=args.device,
        batch_size=args.batch_size,
        threads=args.threads,
    )


def train_main(argv: Sequence[str] | None = None) -> None:
    """Train from observed slide counts or fine-tune with spatial weak labels."""
    _configure_cli_logging()
    parser = argparse.ArgumentParser(description="Train or adapt WAND from raw spatial AnnData slides.")
    parser.add_argument("-V", "--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("--input", nargs="+", required=True, type=Path, help="One or more input .h5ad slides")
    parser.add_argument("--output-dir", required=True, type=Path, help="Directory for model.pt and vocabulary")
    parser.add_argument("--config", type=Path, help="Training JSON config; explicit flags override it")
    parser.add_argument("--init-checkpoint", type=Path, help="Pretrained checkpoint for Fit adaptation")
    parser.add_argument("--adapt-vocabulary", action="store_true", help="Build/load a new target vocabulary when adapting from --init-checkpoint")
    parser.add_argument("--ortholog-map", type=Path, help="CSV/TSV/JSON mapping target native genes to pretrained genes (implies --adapt-vocabulary)")
    parser.add_argument("--source-species", choices=("human", "mouse"), help="Source checkpoint species lookup when adapting from an ortholog_index checkpoint")
    parser.add_argument("--vocabulary", type=Path, help="Optional fixed gene_vocabulary.json")
    parser.add_argument("--species", nargs="+", help="human or mouse; one name or one per input slide")
    parser.add_argument("--matrix-layer", default=None, help="Count matrix layer in input .h5ad (default: X)")
    parser.add_argument("--symbol-column", help="Optional adata.var column holding gene symbols")
    parser.add_argument("--domain-column", nargs="+", help="External adata.obs domain columns, separated by spaces or commas")
    parser.add_argument("--domain-method", choices=("multiscale_kmeans", "banksy_kmeans", "spatial_ward", "spatial_leiden"), help="Built-in spatial-domain clustering method")
    parser.add_argument("--domain-k", help="Comma-separated positive domain counts, such as 8 or 6,8,10")
    parser.add_argument("--domain-resolution", help="Comma-separated positive resolutions for spatial_leiden")
    parser.add_argument("--banksy-lambda", type=float, help="Spatial feature weight for banksy_kmeans (0 to 1)")
    targets = parser.add_mutually_exclusive_group()
    targets.add_argument("--genes", help="Comma-separated target genes; omitted = select automatically")
    targets.add_argument("--genes-file", type=Path, help="One gene per line; blank and # comment lines ignored")
    parser.add_argument("--max-genes", type=int, default=128, help="Max auto-selected target genes per slide (default: 128)")
    parser.add_argument("--epochs", type=int, help="Number of training epochs (default: 20)")
    parser.add_argument("--lr", type=float, help="AdamW learning rate (default: 5e-5)")
    parser.add_argument("--weight-decay", type=float, help="AdamW weight decay (default: 1e-4)")
    parser.add_argument("--grad-clip-norm", type=float, help="Max gradient L2 norm (default: 1.0)")
    parser.add_argument("--checkpoint-every", type=int, help="Save periodic checkpoints every N epochs")
    parser.add_argument("--batch-size", type=int, help="Spot batch size (default: 256)")
    parser.add_argument("--lr-schedule", choices=("constant", "cosine"), help="Learning-rate schedule (default: cosine)")
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=None, help="Enable/disable CUDA automatic mixed precision")
    parser.add_argument("--context-resampling", action=argparse.BooleanOptionalAction, default=None, help="Enable/disable per-epoch context gene resampling")
    parser.add_argument("--context-stable-per-role", type=int, help="Top ranked context genes retained each epoch per role (default: 16)")
    parser.add_argument("--context-pool-per-role", type=int, help="Candidate context pool size per role for resampling (default: 64)")
    parser.add_argument("--seed", type=int, help="Random seed (default: 42)")
    parser.add_argument("--device", help="Execution device: auto, cpu, or cuda")
    parser.add_argument("--threads", type=int, help="PyTorch CPU thread count")
    parser.add_argument("--allow-uncertified", action="store_true", help="Include target genes even when no domain passes enrichment testing")
    args = parser.parse_args(argv)

    species: str | list[str] | None = None
    if args.species is not None:
        names = [name.strip() for token in args.species for name in token.split(",")]
        if any(name not in {"human", "mouse"} for name in names):
            parser.error("--species entries must be 'human' or 'mouse'.")
        if len(names) not in (1, len(args.input)):
            parser.error("--species requires one entry or one entry per input slide.")
        species = names[0] if len(names) == 1 else names

    sections = json.loads(args.config.read_text(encoding="utf-8")) if args.config else {}
    if not isinstance(sections, dict):
        raise ValueError("Training configuration JSON must contain an object.")
    if args.domain_column is not None and any(value is not None for value in (
        args.domain_method, args.domain_k, args.domain_resolution, args.banksy_lambda,
    )):
        parser.error("--domain-column cannot be combined with built-in domain clustering flags.")
    if args.domain_k is not None and args.domain_resolution is not None:
        parser.error("--domain-k and --domain-resolution cannot be combined.")
    domain_column: str | list[str] | None = None
    if args.domain_column is not None:
        columns = [name.strip() for token in args.domain_column for name in token.split(",") if name.strip()]
        if not columns:
            parser.error("--domain-column requires at least one non-empty column name.")
        domain_column = columns[0] if len(columns) == 1 else columns
    supervision_values = dict(sections.get("supervision", {}))
    if args.domain_method is not None:
        supervision_values["domain_method"] = args.domain_method
    if args.domain_k is not None:
        try:
            ks = tuple(int(value) for value in args.domain_k.split(","))
            if not ks or any(value < 1 for value in ks):
                raise ValueError
        except ValueError:
            parser.error("--domain-k must contain comma-separated positive integers.")
        supervision_values["k_values"] = ks
    effective_method = supervision_values.get("domain_method", "multiscale_kmeans")
    if args.domain_resolution is not None:
        if effective_method != "spatial_leiden":
            parser.error("--domain-resolution requires --domain-method spatial_leiden.")
        try:
            resolutions = tuple(float(value) for value in args.domain_resolution.split(","))
            if not resolutions or any(not np.isfinite(value) or value <= 0 for value in resolutions):
                raise ValueError
        except ValueError:
            parser.error("--domain-resolution must contain comma-separated positive finite floats.")
        supervision_values["domain_resolutions"] = resolutions
    if args.banksy_lambda is not None:
        if effective_method != "banksy_kmeans":
            parser.error("--banksy-lambda requires --domain-method banksy_kmeans.")
        if not np.isfinite(args.banksy_lambda) or not 0 <= args.banksy_lambda <= 1:
            parser.error("--banksy-lambda must be finite and between 0 and 1.")
        supervision_values["banksy_lambda"] = args.banksy_lambda
    supervision = SupervisionConfig.from_dict(supervision_values)
    training = TrainConfig.from_dict(sections.get("train", {}))
    overrides = {
        "epochs": args.epochs, "learning_rate": args.lr, "weight_decay": args.weight_decay,
        "batch_size": args.batch_size, "lr_schedule": args.lr_schedule, "use_amp": args.amp,
        "seed": args.seed, "device": args.device, "threads": args.threads,
        "matrix_layer": args.matrix_layer,
        "grad_clip_norm": args.grad_clip_norm, "checkpoint_every": args.checkpoint_every,
        "context_resampling": args.context_resampling,
        "context_stable_per_role": args.context_stable_per_role,
        "context_pool_per_role": args.context_pool_per_role,
    }
    training = replace(training, **{key: value for key, value in overrides.items() if value is not None})
    slides = [ad.read_h5ad(path) for path in args.input]
    genes = None
    if args.genes is not None or args.genes_file is not None:
        genes = _target_genes(
            slides[0], args.genes.split(",") if args.genes is not None else None,
            args.genes_file, False,
        )
    summary = train_from_anndata(
        slides, args.output_dir, slide_ids=[path.stem for path in args.input],
        genes=genes, max_genes=args.max_genes, domain_column=domain_column,
        symbol_column=args.symbol_column,
        init_checkpoint=args.init_checkpoint, vocabulary=args.vocabulary, species=species,
        adapt_vocabulary=args.adapt_vocabulary, ortholog_map=args.ortholog_map,
        source_species=args.source_species,
        model_config=ModelConfig.from_dict(sections.get("model", {})),
        context_config=ContextConfig.from_dict(sections.get("context", {})),
        supervision_config=supervision,
        loss_config=LossConfig.from_dict(sections.get("loss", {})), train_config=training,
        allow_uncertified=args.allow_uncertified,
    )
    print(json.dumps({key: summary[key] for key in ("checkpoint", "vocabulary", "n_samples", "trained_genes")}))


def ortholog_vocab_main(argv: Sequence[str] | None = None) -> None:
    """Build a shared human-mouse vocabulary from public HGNC and MGI tables."""
    parser = argparse.ArgumentParser(description="Build a strict human-mouse 1-to-1 ortholog vocabulary.")
    parser.add_argument("-V", "--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("--human-slides", nargs="*", type=Path, default=(), help="Human .h5ad slides to collect gene symbols from")
    parser.add_argument("--mouse-slides", nargs="*", type=Path, default=(), help="Mouse .h5ad slides to collect gene symbols from")
    parser.add_argument("--human-genes-file", type=Path, help="Optional newline-delimited human gene symbol list")
    parser.add_argument("--mouse-genes-file", type=Path, help="Optional newline-delimited mouse gene symbol list")
    parser.add_argument("--symbol-column", default=None, help="Optional adata.var column holding gene symbols")
    parser.add_argument("--mgi", required=True, type=Path, help="Path to MGI HOM_MouseHumanSequence.rpt")
    parser.add_argument("--hgnc", required=True, type=Path, help="Path to HGNC hgnc_complete_set.txt")
    parser.add_argument("--output", required=True, type=Path, help="Output ortholog_vocabulary.json path")
    parser.add_argument("--mapping-csv", type=Path, help="Optional CSV output of resolved gene mappings")
    parser.add_argument("--summary-json", type=Path, help="Optional JSON output of vocabulary summary counts")
    args = parser.parse_args(argv)

    human = collect_species_genes(
        args.human_slides, (args.human_genes_file,) if args.human_genes_file else (),
        symbol_column=args.symbol_column,
    )
    mouse = collect_species_genes(
        args.mouse_slides, (args.mouse_genes_file,) if args.mouse_genes_file else (),
        symbol_column=args.symbol_column,
    )
    if not human and not mouse:
        parser.error("At least one human or mouse gene is required.")
    vocabulary, summary = build_ortholog_vocabulary(human, mouse, mgi_path=args.mgi, hgnc_path=args.hgnc)
    write_ortholog_vocabulary(
        args.output, vocabulary, mapping_csv_path=args.mapping_csv,
        summary_path=args.summary_json, summary=summary,
    )
    print(json.dumps(summary, indent=2))


def evaluate_main(argv: Sequence[str] | None = None) -> None:
    """Parse paths and evaluate Raw and WAND counts against a registered reference."""
    _configure_cli_logging()
    parser = argparse.ArgumentParser(
        description="Evaluate per-gene Raw and WAND counts against a registered reference."
    )
    parser.add_argument("-V", "--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("--raw", required=True, type=Path, help="Raw spatial AnnData (.h5ad)")
    parser.add_argument("--raw-layer", default="X", help="Count matrix layer in raw .h5ad (default: X)")
    parser.add_argument("--estimate", required=True, type=Path, help="WAND output .h5ad containing layers['denoised_counts']")
    parser.add_argument("--estimate-layer", default="denoised_counts", help="Estimate matrix layer (default: denoised_counts)")
    parser.add_argument("--reference", required=True, type=Path, help="Spot-aligned reference .h5ad")
    parser.add_argument("--reference-layer", default="mean_count_per_cell", help="Reference matrix layer (default: mean_count_per_cell)")
    parser.add_argument("--valid-column", default="reference_valid", help="Reference validity column; empty string disables filtering")
    parser.add_argument("--no-valid-column", action="store_true", help="Evaluate all reference spots")
    targets = parser.add_mutually_exclusive_group(required=True)
    targets.add_argument("--genes", help="Comma-separated genes to evaluate")
    targets.add_argument("--genes-file", type=Path, help="One gene per line; blank and # comment lines ignored")
    parser.add_argument("--output-dir", required=True, type=Path, help="Directory for metrics.csv")
    args = parser.parse_args(argv)

    if args.genes_file is not None:
        genes = [
            line.strip() for line in args.genes_file.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        ]
    else:
        genes = [gene.strip() for gene in args.genes.split(",") if gene.strip()]
    if not genes:
        parser.error("At least one gene is required for evaluation.")
    evaluate_registered(
        raw_path=args.raw,
        raw_layer=args.raw_layer,
        estimate_path=args.estimate,
        reference_path=args.reference,
        genes=genes,
        estimate_layer=args.estimate_layer,
        reference_layer=args.reference_layer,
        valid_column=None if args.no_valid_column else args.valid_column or None,
        output_dir=args.output_dir,
    )
