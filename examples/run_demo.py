"""Self-contained synthetic demo of automatic context selection and WAND denoising."""

from __future__ import annotations

import argparse
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import torch

from wand.data import GeneIdentityStore, build_niche_cache, canonical_symbol, select_context_genes
from wand.inference import build_adjusted_adata
from wand.model import build_model


@torch.no_grad()
def run_demo(output_dir: str | Path, *, seed: int = 42) -> Path:
    """Write adjusted synthetic counts using automatically selected niche contexts."""
    generator = np.random.default_rng(seed)
    counts = generator.poisson(2.5, size=(49, 12)).astype(np.float32)
    counts[generator.random(counts.shape) < 0.25] = 0
    genes = [f"DEMO_G{i}" for i in range(12)]
    coords = np.stack(np.meshgrid(np.arange(7), np.arange(7)), axis=-1).reshape(-1, 2)
    source = ad.AnnData(
        counts,
        obs=pd.DataFrame(index=[f"spot_{i}" for i in range(49)]),
        var=pd.DataFrame(index=genes),
    )
    source.obsm["spatial"] = coords

    targets = genes[:3]
    contexts, roles = select_context_genes(
        source, targets, matrix_layer="X", per_role=4, neighbors=4
    )
    identity = GeneIdentityStore.canonical_index(genes)
    cache = build_niche_cache(
        counts,
        genes,
        coords,
        context_gene_count=8,
        ring_ks=(4, 8, 16, 32),
        gene_identity_store=identity,
        candidate_genes=genes,
    )
    torch.manual_seed(seed)
    model = build_model(
        {
            "hidden_dim": 32,
            "gene_dim": 16,
            "num_heads": 4,
            "transformer_layers": 1,
            "dropout": 0.0,
            "gene_embedding_size": identity.embedding_size,
            "axial_hidden_dim": 16,
            "axial_heads": 4,
            "role_capacity": 4,
            "axial_ffn_dropout": 0.0,
        }
    ).eval()

    scores: dict[str, list[np.ndarray]] = {
        key: []
        for key in ("C_exist", "C_local", "C_meso", "P_hard_negative", "P_negative", "uncertainty")
    }
    for display in targets:
        key = canonical_symbol(display)
        batch = cache.batch_sample(
            np.arange(len(counts)),
            key,
            context_genes=contexts[key],
            context_roles=roles[key],
        )
        predictions = model(**{k: torch.from_numpy(v) for k, v in batch.items()})
        predictions["P_negative"] = predictions["class_logits"].softmax(dim=-1)[:, 1]
        for score_key in scores:
            scores[score_key].append(predictions[score_key].numpy())

    adjusted = build_adjusted_adata(
        source,
        genes=targets,
        niche_outputs={k: np.stack(v, axis=1) for k, v in scores.items()},
    )
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    path = output / "adjusted.h5ad"
    adjusted.write_h5ad(path)
    return path


def main() -> int:
    """Parse demo options and report the generated AnnData path."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    print(run_demo(args.output, seed=args.seed))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
