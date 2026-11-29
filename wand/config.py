"""Standard-library configurations for WAND models, supervision, and inference."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
import json
from numbers import Integral, Real
from pathlib import Path
from typing import Any, Literal, Mapping, TypeVar

_ConfigT = TypeVar("_ConfigT", bound="_JSONConfig")


@dataclass
class _JSONConfig:
    """Share dictionary and JSON serialization across configuration dataclasses."""

    def to_dict(self) -> dict[str, Any]:
        """Return configuration fields, including nested configurations."""
        return asdict(self)

    @classmethod
    def from_dict(cls: type[_ConfigT], data: Mapping[str, Any]) -> _ConfigT:
        """Construct a configuration from its named fields."""
        return cls(**dict(data))

    @classmethod
    def from_json(cls: type[_ConfigT], path: str | Path) -> _ConfigT:
        """Read a configuration from a JSON object file."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("Configuration JSON must contain an object.")
        return cls.from_dict(data)

    def to_json(self, path: str | Path) -> Path:
        """Write the configuration as indented JSON and return its path."""
        output = Path(path)
        output.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        return output


@dataclass
class ModelConfig(_JSONConfig):
    """Structural parameters used to construct a checkpoint-compatible WAND model."""

    feature_dim: int = 7
    num_scales: int = 5
    gene_embedding_size: int = 8192
    hidden_dim: int = 128
    gene_dim: int = 64
    num_heads: int = 4
    transformer_layers: int = 4
    dropout: float = 0.1
    n_classes: int = 4
    axial_hidden_dim: int = 64
    axial_heads: int = 4
    role_capacity: int = 32
    axial_attention_dropout: float = 0.0
    axial_ffn_dropout: float = 0.1

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ModelConfig:
        """Read model fields from a checkpoint or config mapping, ignoring unrelated keys."""
        values = {item.name: data[item.name] for item in fields(cls) if item.name in data}
        return cls(**values)


@dataclass
class ContextConfig(_JSONConfig):
    """Dual-role gene selection and spatial ring-cache parameters."""

    context_gene_count: int = 64
    per_role: int = 32
    neighbors: int = 6
    tau: float = 2.5
    min_detection: float = 0.01
    max_candidates: int = 8192
    chunk_size: int = 16
    ring_ks: tuple[int, ...] = (8, 16, 32, 64)
    distance_multiplier: float = 4.5

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ContextConfig:
        """Read context parameters, restoring ring sizes to an integer tuple."""
        values = dict(data)
        if "ring_ks" in values:
            values["ring_ks"] = tuple(int(value) for value in values["ring_ks"])
        return cls(**values)


@dataclass
class SupervisionConfig(_JSONConfig):
    """Certification, source consensus, and spatial weak-label thresholds."""

    alpha: float = 0.05
    min_domain_spots: int = 12
    global_source_fraction: float = 4 / 6
    local_structure_fraction: float = 0.5
    min_component_size: int = 3
    max_halo_graph_distance: int = 3
    k_values: tuple[int, ...] = (6, 8, 10, 12, 15, 18)
    block_size: int = 32
    n_permutations: int = 200
    n_bootstrap: int = 200
    min_lcf: float = 0.35
    active_tissue_quantile: float = 0.20
    q_low: float = 0.30
    q_mid: float = 0.50
    q_hi: float = 0.78
    domain_method: Literal["multiscale_kmeans", "banksy_kmeans", "spatial_ward", "spatial_leiden"] = "multiscale_kmeans"
    domain_resolutions: tuple[float, ...] | None = None
    banksy_lambda: float = 0.8

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SupervisionConfig:
        """Read supervision parameters, normalizing domain counts and resolutions."""
        values = dict(data)
        if "k_values" in values:
            counts = values["k_values"]
            if isinstance(counts, Integral) and not isinstance(counts, bool):
                counts = (counts,)
            try:
                counts = tuple(counts)
            except TypeError as error:
                raise ValueError("k_values must be an integer or a sequence of integers.") from error
            if any(isinstance(value, bool) or not isinstance(value, Integral) for value in counts):
                raise ValueError("k_values must be an integer or a sequence of integers.")
            values["k_values"] = tuple(int(value) for value in counts)
        if values.get("domain_resolutions") is not None:
            resolutions = values["domain_resolutions"]
            if isinstance(resolutions, Real) and not isinstance(resolutions, bool):
                resolutions = (resolutions,)
            try:
                resolutions = tuple(resolutions)
            except TypeError as error:
                raise ValueError("domain_resolutions must be a number or a sequence of numbers.") from error
            if any(isinstance(value, bool) or not isinstance(value, Real) for value in resolutions):
                raise ValueError("domain_resolutions must be a number or a sequence of numbers.")
            values["domain_resolutions"] = tuple(float(value) for value in resolutions)
        return cls(**values)


@dataclass
class LossConfig(_JSONConfig):
    """Class and auxiliary-task weights for weakly supervised training."""

    class_weights: tuple[float, float, float, float] = (1.0, 1.0, 1.35, 0.25)
    exist_weight: float = 0.7
    hard_weight: float = 0.7
    uncertainty_weight: float = 0.15
    local_meso_weight: float = 0.2
    local_weight: float = 0.5
    meso_weight: float = 0.5
    hard_supervision_all_labeled: bool = True

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> LossConfig:
        """Read loss parameters, requiring four floating-point class weights."""
        values = dict(data)
        if "class_weights" in values:
            weights = tuple(float(value) for value in values["class_weights"])
            if len(weights) != 4:
                raise ValueError("class_weights must contain exactly four values.")
            values["class_weights"] = weights
        return cls(**values)


@dataclass
class TrainConfig(_JSONConfig):
    """Optimization schedule, random seed, precision, and training device."""

    epochs: int = 20
    learning_rate: float = 5e-5
    weight_decay: float = 1e-4
    lr_schedule: Literal["constant", "cosine"] = "cosine"
    min_lr_ratio: float = 0.1
    use_amp: bool = True
    seed: int | None = 42
    device: str = "auto"
    batch_size: int = 256
    matrix_layer: str = "X"
    threads: int | None = None
    grad_clip_norm: float | None = 1.0
    checkpoint_every: int | None = None
    context_resampling: bool = True
    context_stable_per_role: int = 16
    context_pool_per_role: int = 64


@dataclass
class AdjustmentConfig(_JSONConfig):
    """Existence, local, and mesoscopic support weights for count adjustment."""

    exist_weight: float = 0.5
    local_weight: float = 0.25
    meso_weight: float = 0.25


@dataclass
class InferenceConfig(_JSONConfig):
    """Inference execution options with nested context and adjustment settings."""

    matrix_layer: str = "X"
    context_layer: str | None = None
    device: str = "auto"
    batch_size: int = 256
    threads: int | None = None
    context: ContextConfig = field(default_factory=ContextConfig)
    adjustment: AdjustmentConfig = field(default_factory=AdjustmentConfig)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> InferenceConfig:
        """Restore nested context and adjustment configurations from dictionaries."""
        values = dict(data)
        if isinstance(values.get("context"), Mapping):
            values["context"] = ContextConfig.from_dict(values["context"])
        if isinstance(values.get("adjustment"), Mapping):
            values["adjustment"] = AdjustmentConfig.from_dict(values["adjustment"])
        return cls(**values)
