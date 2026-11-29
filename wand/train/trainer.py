"""Optimization loop over prepared weak-supervision batches."""

from __future__ import annotations

from dataclasses import replace
import json
import logging
from pathlib import Path
from time import perf_counter
from typing import Any, Callable, Literal, Mapping, Sequence

import anndata as ad
import numpy as np
import torch

from ..config import ContextConfig, LossConfig, ModelConfig, SupervisionConfig, TrainConfig
from ..data import load_ortholog_map
from ..data.identity import GeneIdentityStore, canonical_symbol, strip_species_prefix
from ..data.io import gene_names, resolve_path
from ..model import WANDModel, build_model, load_model_checkpoint, resolve_device, save_model_checkpoint
from .dataset import SupervisionBatchLoader, prepare_slide_supervision
from .losses import compute_multitask_loss

logger = logging.getLogger("wand.train")

_MODEL_INPUT_FIELDS = (
    "context_features",
    "context_gene_ids",
    "target_gene_id",
    "context_mask",
    "context_role_ids",
)


class _Unset:
    """Mark an omitted nullable training override."""


_UNSET = _Unset()


def fit_batches(
    model,
    batches,
    *,
    epochs: int | None = None,
    learning_rate: float | None = None,
    weight_decay: float | None = None,
    lr_schedule: Literal["constant", "cosine"] | None = None,
    min_lr_ratio: float | None = None,
    use_amp: bool | None = None,
    seed: int | None | _Unset = _UNSET,
    device: str | None = None,
    loss_options: dict | None = None,
    config: TrainConfig | None = None,
    loss_config: LossConfig | None = None,
    grad_clip_norm: float | None | _Unset = _UNSET,
    on_epoch_end: Callable[[int, dict[str, float | int]], None] | None = None,
) -> list[dict[str, float | int]]:
    """Train prepared batches, inheriting omitted options from the configuration.

    Explicit None disables gradient clipping or seeding; threads=None preserves
    the current PyTorch thread count.
    """
    config = config or TrainConfig()
    epochs = config.epochs if epochs is None else epochs
    learning_rate = config.learning_rate if learning_rate is None else learning_rate
    weight_decay = config.weight_decay if weight_decay is None else weight_decay
    schedule = config.lr_schedule if lr_schedule is None else lr_schedule
    min_lr_ratio = config.min_lr_ratio if min_lr_ratio is None else min_lr_ratio
    use_amp = config.use_amp if use_amp is None else use_amp
    resolved_seed = config.seed if isinstance(seed, _Unset) else seed
    device = config.device if device is None else device
    clip_norm = config.grad_clip_norm if isinstance(grad_clip_norm, _Unset) else grad_clip_norm
    if clip_norm is not None and not clip_norm > 0:
        raise ValueError("grad_clip_norm must be positive.")
    if config.threads is not None:
        if config.threads < 1:
            raise ValueError("threads must be positive.")
        torch.set_num_threads(config.threads)
    resolved_loss_options = {"config": loss_config, **(loss_options or {})}
    if resolved_seed is not None:
        torch.manual_seed(int(resolved_seed))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(resolved_seed))

    target_device = resolve_device(device)
    amp_enabled = bool(use_amp and target_device.type == "cuda")
    model.to(target_device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)

    scheduler = None
    if schedule == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(int(epochs), 1),
            eta_min=float(learning_rate) * float(min_lr_ratio),
        )
    elif schedule != "constant":
        raise ValueError(f"Unsupported lr_schedule: {schedule}")

    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    history: list[dict[str, float | int]] = []
    for epoch in range(epochs):
        started = perf_counter()
        total = 0.0
        for batch in batches:
            tensors = {}
            for name, value in batch.items():
                if name == "context_mask":
                    dtype = torch.bool
                elif name in {"context_gene_ids", "target_gene_id", "context_role_ids", "label_class"}:
                    dtype = torch.long
                else:
                    dtype = torch.float32
                tensors[name] = torch.as_tensor(value, device=target_device, dtype=dtype)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=target_device.type, enabled=amp_enabled):
                out = model(**{key: tensors[key] for key in _MODEL_INPUT_FIELDS})
            loss_inputs = {k: v.float() for k, v in out.items()} if amp_enabled else out
            loss, _ = compute_multitask_loss(loss_inputs, tensors, **resolved_loss_options)
            if amp_enabled:
                scaler.scale(loss).backward()
                if clip_norm is not None:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), float(clip_norm))
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                if clip_norm is not None:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), float(clip_norm))
                optimizer.step()
            total += float(loss.detach().cpu())
        current_lr = float(optimizer.param_groups[0]["lr"])
        if scheduler is not None:
            scheduler.step()
        record: dict[str, float | int] = {
            "epoch": epoch + 1,
            "mean_loss": total / len(batches),
            "steps": len(batches),
            "lr": current_lr,
        }
        history.append(record)
        logger.info(
            "Epoch %d/%d: mean_loss=%.6f lr=%.6g steps=%d elapsed=%.2fs",
            epoch + 1, epochs, record["mean_loss"], current_lr, len(batches),
            perf_counter() - started,
        )
        if on_epoch_end is not None:
            on_epoch_end(epoch + 1, record)
    return history


def _validate_training_options(
    adatas: Sequence[ad.AnnData], slide_ids: Sequence[str] | None,
    training: TrainConfig, max_genes: int,
) -> None:
    if not adatas:
        raise ValueError("At least one AnnData slide is required for training.")
    if slide_ids is not None and len(slide_ids) != len(adatas):
        raise ValueError("slide_ids must contain one identifier per AnnData slide.")
    if training.epochs < 1:
        raise ValueError("epochs must be at least one.")
    if training.batch_size < 1:
        raise ValueError("batch_size must be positive.")
    if training.threads is not None and training.threads < 1:
        raise ValueError("threads must be positive.")
    if max_genes < 1:
        raise ValueError("max_genes must be positive.")
    if training.grad_clip_norm is not None and not training.grad_clip_norm > 0:
        raise ValueError("grad_clip_norm must be positive.")
    if training.checkpoint_every is not None and training.checkpoint_every < 1:
        raise ValueError("checkpoint_every must be at least one.")
    if training.context_stable_per_role < 0:
        raise ValueError("context_stable_per_role must be nonnegative.")
    if training.context_pool_per_role < 1:
        raise ValueError("context_pool_per_role must be positive.")


def _seed_training(training: TrainConfig) -> None:
    if training.threads is not None:
        torch.set_num_threads(training.threads)
    if training.seed is not None:
        np.random.seed(int(training.seed))
        torch.manual_seed(int(training.seed))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(training.seed))


def _slide_species(species: str | Sequence[str] | None, n_slides: int) -> Sequence[str | None]:
    if species is None:
        return [None] * n_slides
    names = [species] if isinstance(species, str) else list(species)
    if any(name not in ("human", "mouse") for name in names):
        raise ValueError("species entries must be 'human' or 'mouse'.")
    if len(names) == 1:
        return names * n_slides
    if len(names) != n_slides:
        raise ValueError("species must contain one entry or one entry per AnnData slide.")
    return list(names)


def _initialize_vocabulary(
    adatas: Sequence[ad.AnnData], vocabulary_source: Path | None,
    species: Sequence[str | None], symbol_column: str | None,
) -> tuple[list[GeneIdentityStore], str]:
    if vocabulary_source is not None:
        identities: dict[str | None, GeneIdentityStore] = {}
        for name in species:
            if name not in identities:
                identities[name] = GeneIdentityStore.from_json(vocabulary_source, species=name)
        return (
            [identities[name] for name in species],
            vocabulary_source.read_text(encoding="utf-8"),
        )
    identity = GeneIdentityStore.canonical_index(
        gene for slide in adatas for gene in gene_names(slide, symbol_column=symbol_column)
    )
    vocabulary_text = json.dumps(
        {
            "mode": "canonical_index",
            "genes": list(identity.gene_to_id),
            "embedding_size": identity.embedding_size,
        },
        indent=2,
    ) + "\n"
    return [identity] * len(adatas), vocabulary_text


def _initialize_native_embeddings(
    model: WANDModel, source_model: WANDModel,
    identities: Sequence[GeneIdentityStore], source_identity: GeneIdentityStore,
    ortholog_map: str | Path | Mapping[str, str] | None,
) -> dict[str, str | int]:
    mapping: dict[str, str] = {}
    entries = load_ortholog_map(ortholog_map) if isinstance(ortholog_map, (str, Path)) else ortholog_map
    for gene, source in (entries or {}).items():
        key, value = canonical_symbol(gene), canonical_symbol(source)
        if key not in ("", "NA", "NAN") and value not in ("", "NA", "NAN"):
            mapping.setdefault(key, value)
    model.load_state_dict({
        **source_model.state_dict(), "gene_embedding.weight": model.gene_embedding.weight,
    }, strict=True)
    genes_by_id: dict[int, list[str]] = {}
    for identity in identities:
        for gene, index in identity.gene_to_id.items():
            if index > 0:
                genes_by_id.setdefault(index, []).append(gene)
    counts = dict.fromkeys((
        "initialized_from_ortholog_map", "initialized_from_symbol_match", "initialized_from_unknown",
    ), 0)
    source_weight = source_model.gene_embedding.weight
    with torch.no_grad():
        model.gene_embedding.weight.copy_(source_weight[0].expand_as(model.gene_embedding.weight))
        for target_id in sorted(genes_by_id):
            aliases = sorted(set(genes_by_id[target_id]))
            source_id = 0
            origin = "initialized_from_unknown"
            for gene in aliases:
                mapped = mapping.get(canonical_symbol(gene), mapping.get(strip_species_prefix(gene), ""))
                if mapped:
                    source_id = source_identity.encode(mapped)
                    if source_id > 0:
                        origin = "initialized_from_ortholog_map"
                        break
            if source_id == 0:
                for gene in aliases:
                    source_id = source_identity.encode(gene)
                    if source_id > 0:
                        origin = "initialized_from_symbol_match"
                        break
            model.gene_embedding.weight[target_id].copy_(source_weight[source_id])
            counts[origin] += 1
    return {"mode": "native_vocabulary", "total_genes": len(genes_by_id), **counts}


def _vocabularies_equivalent(
    source_path: Path, vocabulary_path: Path, identity: GeneIdentityStore,
) -> bool:
    source = json.loads(source_path.read_text(encoding="utf-8"))
    vocabulary = json.loads(vocabulary_path.read_text(encoding="utf-8"))
    mode = source.get("mode", "canonical_index")
    if mode != vocabulary.get("mode", "canonical_index"):
        return False
    if mode == "ortholog_index":
        species = source["species_to_gene_id"].keys()
        if species != vocabulary["species_to_gene_id"].keys():
            return False
        pairs = [
            (GeneIdentityStore.from_json(source_path, species=name),
             GeneIdentityStore.from_json(vocabulary_path, species=name))
            for name in species
        ]
    else:
        pairs = [(GeneIdentityStore.from_json(source_path), identity)]
    return all(
        (left.embedding_size, left.strip_prefix, dict(left.gene_to_id))
        == (right.embedding_size, right.strip_prefix, dict(right.gene_to_id))
        for left, right in pairs
    )


def _initialize_model_and_vocabulary(
    adatas: Sequence[ad.AnnData], training: TrainConfig, context: ContextConfig,
    model_config: ModelConfig | None, init_checkpoint: str | Path | None,
    vocabulary: str | Path | None, species: Sequence[str | None], symbol_column: str | None,
    adapt_vocabulary: bool, ortholog_map: str | Path | Mapping[str, str] | None,
    source_species: str | None,
) -> tuple[Any, ModelConfig, ContextConfig, list[GeneIdentityStore], str, dict[str, Any], dict[str, str | int] | None]:
    target_device = resolve_device(training.device)
    vocabulary_source = Path(vocabulary).expanduser() if vocabulary is not None else None
    adapting = adapt_vocabulary or ortholog_map is not None
    embedding_init = None
    if init_checkpoint is not None:
        source_checkpoint = Path(init_checkpoint).expanduser()
        model, payload = load_model_checkpoint(source_checkpoint, device=target_device)
        source_config = payload["config"]
        architecture = ModelConfig.from_dict(source_config)
        if "context_gene_count" not in source_config:
            raise ValueError("The initial checkpoint must specify context_gene_count.")
        context = replace(
            context, context_gene_count=int(source_config["context_gene_count"]),
            per_role=architecture.role_capacity,
        )
        if adapting:
            if "gene_vocabulary" not in source_config:
                raise ValueError("The initial checkpoint must specify gene_vocabulary when adapting vocabulary.")
            source_vocab_path = resolve_path(source_config["gene_vocabulary"], source_checkpoint.parent)
            source_identity = GeneIdentityStore.from_json(source_vocab_path, species=source_species)
        elif vocabulary_source is None:
            if "gene_vocabulary" not in source_config:
                raise ValueError("Provide a vocabulary for a checkpoint without gene_vocabulary.")
            vocabulary_source = resolve_path(
                source_config["gene_vocabulary"], source_checkpoint.parent
            )
    identities, vocabulary_text = _initialize_vocabulary(
        adatas, vocabulary_source, species, symbol_column
    )
    embedding_size = identities[0].embedding_size
    if any(
        index < 0 or index >= embedding_size
        for identity in identities for index in identity.gene_to_id.values()
    ):
        raise ValueError("Vocabulary gene IDs must fit within embedding_size.")
    if init_checkpoint is not None:
        if adapting:
            source_model = model
            architecture = replace(architecture, gene_embedding_size=embedding_size)
            model = build_model(architecture, device=target_device)
            embedding_init = _initialize_native_embeddings(
                model, source_model, identities, source_identity, ortholog_map,
            )
        elif embedding_size != architecture.gene_embedding_size:
            raise ValueError("Vocabulary embedding_size must match the initial checkpoint.")
        elif vocabulary_source is not None and "gene_vocabulary" in source_config:
            source_vocab_path = resolve_path(source_config["gene_vocabulary"], source_checkpoint.parent)
            if (
                source_vocab_path.is_file()
                and source_vocab_path.resolve() != vocabulary_source.resolve()
                and not _vocabularies_equivalent(source_vocab_path, vocabulary_source, identities[0])
            ):
                raise ValueError(
                    "Vocabulary must match the initial checkpoint. Pass adapt_vocabulary=True "
                    "(--adapt-vocabulary) to remap embeddings."
                )
    else:
        architecture = replace(
            model_config or ModelConfig(), gene_embedding_size=embedding_size,
            role_capacity=context.per_role,
        )
        model = build_model(architecture, device=target_device)
    if context.context_gene_count < 1 or context.per_role < 1:
        raise ValueError("context_gene_count and per_role must be positive.")
    checkpoint_config: dict[str, Any] = {
        **architecture.to_dict(),
        "context_gene_count": context.context_gene_count,
        "gene_vocabulary": "gene_vocabulary.json",
    }
    return model, architecture, context, identities, vocabulary_text, checkpoint_config, embedding_init


def _prepare_training_loader(
    adatas: Sequence[ad.AnnData], slide_ids: Sequence[str] | None,
    genes: Sequence[str] | None, max_genes: int, symbol_column: str | None,
    domain_column: str | Sequence[str] | None, identities: Sequence[GeneIdentityStore], context: ContextConfig,
    supervision: SupervisionConfig, training: TrainConfig, allow_uncertified: bool,
) -> tuple[SupervisionBatchLoader, list[str]]:
    identifiers = (
        [str(identifier) for identifier in slide_ids]
        if slide_ids is not None
        else [f"slide_{index + 1}" for index in range(len(adatas))]
    )
    slides = [
        prepare_slide_supervision(
            slide, slide_id=identifier, genes=genes, max_genes=max_genes,
            matrix_layer=training.matrix_layer, symbol_column=symbol_column,
            domain_column=domain_column, gene_identity_store=identity,
            context_config=context, supervision_config=supervision,
            context_pool_per_role=(
                max(training.context_pool_per_role, context.per_role)
                if training.context_resampling else None
            ),
            random_state=42 if training.seed is None else int(training.seed),
            allow_uncertified=allow_uncertified,
        )
        for slide, identifier, identity in zip(adatas, identifiers, identities)
    ]
    loader = SupervisionBatchLoader(
        slides, batch_size=training.batch_size, shuffle=True, seed=training.seed,
        per_role=context.per_role, context_resampling=training.context_resampling,
        context_stable_per_role=training.context_stable_per_role,
        resampling_seed=0 if training.seed is None else int(training.seed),
    )
    if loader.n_samples == 0:
        raise ValueError(
            "No training samples were produced. Check target expression and source "
            "certification thresholds, or explicitly enable allow_uncertified."
        )
    trained_genes = sorted({gene for slide in slides for gene in slide.target_genes})
    logger.info(
        "Prepared supervision: slides=%d trained_genes=%d total_samples=%d",
        len(slides), len(trained_genes), loader.n_samples,
    )
    return loader, trained_genes


def _write_training_vocabulary(output: Path, vocabulary_text: str) -> Path:
    output.mkdir(parents=True, exist_ok=True)
    vocabulary_path = output / "gene_vocabulary.json"
    vocabulary_path.write_text(vocabulary_text, encoding="utf-8")
    return vocabulary_path


def _periodic_checkpoint_callback(
    model: Any, output: Path, checkpoint_config: dict[str, Any], every: int | None,
) -> Callable[[int, dict[str, float | int]], None] | None:
    if every is None:
        return None

    def save_epoch(epoch: int, record: dict[str, float | int]) -> None:
        """Save eligible epochs with the portable inference configuration."""
        if epoch % every == 0:
            checkpoint_path = save_model_checkpoint(
                output / f"model_epoch_{epoch}.pt", model, checkpoint_config,
                completed_epoch=epoch,
            )
            logger.info("Saved periodic checkpoint: %s", checkpoint_path)

    return save_epoch


def _save_training_bundle(
    output: Path, model: Any, checkpoint_config: dict[str, Any], vocabulary_text: str,
    history: list[dict[str, float | int]], n_slides: int, loader: SupervisionBatchLoader,
    trained_genes: list[str], init_checkpoint: str | Path | None, architecture: ModelConfig,
    context: ContextConfig, supervision: SupervisionConfig, loss: LossConfig,
    training: TrainConfig, embedding_init: dict[str, str | int] | None,
) -> dict[str, Any]:
    vocabulary_path = _write_training_vocabulary(output, vocabulary_text)
    checkpoint_path = save_model_checkpoint(
        output / "model.pt", model, checkpoint_config, completed_epoch=training.epochs
    )
    logger.info("Saved final checkpoint: %s", checkpoint_path)
    history_path = output / "training_history.json"
    metadata = {
        "history": history,
        "n_slides": n_slides,
        "n_samples": int(loader.n_samples),
        "trained_genes": trained_genes,
        "init_checkpoint": str(init_checkpoint) if init_checkpoint is not None else None,
        "embedding_init": embedding_init,
        "model": architecture.to_dict(),
        "context": context.to_dict(),
        "supervision": supervision.to_dict(),
        "loss": loss.to_dict(),
        "train": training.to_dict(),
    }
    history_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return {
        "checkpoint": str(checkpoint_path),
        "vocabulary": str(vocabulary_path),
        "history": history,
        "history_path": str(history_path),
        "n_samples": int(loader.n_samples),
        "trained_genes": trained_genes,
        "embedding_init": embedding_init,
    }


def train_from_anndata(
    adatas: Sequence[ad.AnnData],
    output_dir: str | Path,
    *,
    slide_ids: Sequence[str] | None = None,
    genes: Sequence[str] | None = None,
    max_genes: int = 128,
    matrix_layer: str | None = None,
    symbol_column: str | None = None,
    domain_column: str | Sequence[str] | None = None,
    init_checkpoint: str | Path | None = None,
    adapt_vocabulary: bool = False,
    ortholog_map: str | Path | Mapping[str, str] | None = None,
    source_species: str | None = None,
    vocabulary: str | Path | None = None,
    species: str | Sequence[str] | None = None,
    model_config: ModelConfig | None = None,
    context_config: ContextConfig | None = None,
    supervision_config: SupervisionConfig | None = None,
    loss_config: LossConfig | None = None,
    train_config: TrainConfig | None = None,
    allow_uncertified: bool = False,
) -> dict[str, Any]:
    """Train or adapt observed slide counts and save a model, vocabulary, and history.

    Species may be one name broadcast to all slides or one name per slide.
    An ortholog_index vocabulary must be supplied explicitly or by the initial
    checkpoint when assigning human or mouse identities.
    """
    if (adapt_vocabulary or ortholog_map is not None or source_species is not None) and init_checkpoint is None:
        raise ValueError("adapt_vocabulary, ortholog_map, and source_species require init_checkpoint.")
    if source_species is not None and source_species not in ("human", "mouse"):
        raise ValueError("source_species must be 'human' or 'mouse'.")
    if source_species is not None and not (adapt_vocabulary or ortholog_map is not None):
        raise ValueError("source_species requires adapt_vocabulary or ortholog_map.")
    training = train_config or TrainConfig()
    if matrix_layer is not None:
        training = replace(training, matrix_layer=matrix_layer)
    _validate_training_options(adatas, slide_ids, training, max_genes)
    species_by_slide = _slide_species(species, len(adatas))
    if species is not None and vocabulary is None and (init_checkpoint is None or adapt_vocabulary or ortholog_map is not None):
        raise ValueError("species requires an ortholog_index vocabulary or init_checkpoint.")
    _seed_training(training)
    context = replace(context_config or ContextConfig())
    supervision = supervision_config or SupervisionConfig()
    loss = loss_config or LossConfig()
    model, architecture, context, identities, vocabulary_text, checkpoint_config, embedding_init = (
        _initialize_model_and_vocabulary(
            adatas, training, context, model_config, init_checkpoint,
            vocabulary, species_by_slide, symbol_column,
            adapt_vocabulary, ortholog_map, source_species,
        )
    )
    loader, trained_genes = _prepare_training_loader(
        adatas, slide_ids, genes, max_genes, symbol_column, domain_column,
        identities, context, supervision, training, allow_uncertified,
    )
    output = Path(output_dir).expanduser()
    if training.checkpoint_every is not None:
        _write_training_vocabulary(output, vocabulary_text)
    history = fit_batches(
        model, loader, config=training, loss_config=loss,
        on_epoch_end=_periodic_checkpoint_callback(
            model, output, checkpoint_config, training.checkpoint_every
        ),
    )
    return _save_training_bundle(
        output, model, checkpoint_config, vocabulary_text, history, len(adatas), loader,
        trained_genes, init_checkpoint, architecture, context, supervision, loss, training,
        embedding_init,
    )
