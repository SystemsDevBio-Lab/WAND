"""Gene symbol normalization and fixed-vocabulary identity encoding."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping


def canonical_symbol(symbol: object) -> str:
    """Normalize a gene symbol (strip delimiters, uppercase, drop Ensembl version)."""
    text = str(symbol).strip().split("|")[0].split(";")[0].strip()
    if text.startswith("ENS") and "." in text:
        text = text.split(".")[0]
    return text.upper()


def strip_species_prefix(symbol: object) -> str:
    """Return canonical symbol with leading `HUMAN:` or `MOUSE:` namespace removed."""
    canonical = canonical_symbol(symbol)
    for prefix in ("MOUSE:", "HUMAN:"):
        if canonical.startswith(prefix):
            return canonical[len(prefix) :]
    return canonical


@dataclass
class GeneIdentityStore:
    """Fixed vocabulary mapping normalized gene names to 1-based embedding IDs (0 = unknown)."""

    embedding_size: int
    gene_to_id: Mapping[str, int]
    strip_prefix: bool = False

    @classmethod
    def canonical_index(cls, genes: Iterable[str]) -> GeneIdentityStore:
        """Build a sorted canonical vocabulary with zero reserved for unknown genes."""
        canonical = sorted(set(filter(None, map(canonical_symbol, genes))))
        mapping = {gene: index + 1 for index, gene in enumerate(canonical)}
        return cls(embedding_size=len(mapping) + 1, gene_to_id=mapping)

    @classmethod
    def from_json(
        cls,
        path: str | Path,
        *,
        species: str | None = None,
    ) -> GeneIdentityStore:
        """Load a fixed gene vocabulary JSON (`ortholog_index` or `canonical_index`)."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("mode") == "ortholog_index":
            if species is None:
                raise ValueError(
                    "`species` ('human' or 'mouse') is required for ortholog_index vocabularies."
                )
            mapping = {
                strip_species_prefix(native): int(index)
                for native, index in data["species_to_gene_id"][species].items()
            }
            return cls(
                embedding_size=int(data["embedding_size"]),
                gene_to_id=mapping,
                strip_prefix=True,
            )
        mapping = {}
        for index, gene in enumerate(data["genes"]):
            mapping.setdefault(canonical_symbol(gene), index + 1)
        size = int(data.get("embedding_size", len(data["genes"]) + 1))
        return cls(embedding_size=size, gene_to_id=mapping, strip_prefix=False)

    def encode(self, gene: str) -> int:
        """Return the normalized gene's embedding ID, or zero when unknown."""
        key = strip_species_prefix(gene) if self.strip_prefix else canonical_symbol(gene)
        return int(self.gene_to_id.get(key, 0))
