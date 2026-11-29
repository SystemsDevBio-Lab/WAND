"""Build strict human-mouse ortholog vocabularies from public MGI and HGNC tables."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

from .identity import canonical_symbol, strip_species_prefix
from .io import gene_names


def load_ortholog_map(path: str | Path) -> dict[str, str]:
    """Load normalized native-to-source gene mappings from JSON, CSV, or TSV."""
    source = Path(path).expanduser()
    text = source.read_text(encoding="utf-8-sig")
    pairs: Iterable[tuple[object, object]]
    if source.suffix.lower() == ".json":
        data = json.loads(text)
        if not isinstance(data, dict):
            raise ValueError("Ortholog map JSON must contain an object.")
        pairs = data.items()
    else:
        lines = [line for line in text.splitlines() if line.strip()]
        if not lines:
            return {}
        rows = list(csv.reader(lines, delimiter="\t" if "\t" in lines[0] else ","))
        rows = [row for row in rows if len(row) >= 2]
        if not rows:
            return {}
        header = [column.strip().lower() for column in rows[0]]
        columns = (0, 1)
        for target, source_gene in (
            ("native_gene", "source_gene"),
            ("target_gene", "source_gene"),
            ("gene", "ortholog"),
            ("native_id", "human_symbol"),
        ):
            if target in header and source_gene in header:
                columns = (header.index(target), header.index(source_gene))
                rows = rows[1:]
                break
        else:
            generic_headers = {"native", "target", "source", "ortholog", "gene", "symbol", "id"}
            if all(name in generic_headers or name.startswith(("column", "field")) for name in header[:2]):
                rows = rows[1:]
        pairs = ((row[columns[0]], row[columns[1]]) for row in rows if len(row) > max(columns))
    mapping: dict[str, str] = {}
    for native, source_value in pairs:
        if native is None or source_value is None:
            continue
        target, ortholog = canonical_symbol(native), canonical_symbol(source_value)
        if target not in {"", "NA", "NAN"} and ortholog not in {"", "NA", "NAN"}:
            mapping.setdefault(target, ortholog)
    return mapping


def build_ortholog_vocabulary(
    human_genes: Iterable[str],
    mouse_genes: Iterable[str],
    *,
    mgi_path: str | Path,
    hgnc_path: str | Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build a shared vocabulary using unambiguous, strict one-to-one orthologs.

    Approved HGNC symbols take precedence over aliases. Conflicting identifiers,
    aliases, paralog groups, and non-unique pairs never create shared gene IDs.
    Native genes without a resolved ortholog retain a species-specific identity.
    """
    approved: set[str] = set()
    aliases: dict[str, set[str]] = defaultdict(set)
    hgnc_ids: dict[str, set[str]] = defaultdict(set)
    entrez_ids: dict[str, set[str]] = defaultdict(set)
    with Path(hgnc_path).expanduser().open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            symbol = strip_species_prefix(row.get("symbol", ""))
            if row.get("status", "").strip() != "Approved" or not symbol:
                continue
            approved.add(symbol)
            for column, index in (("hgnc_id", hgnc_ids), ("entrez_id", entrez_ids)):
                identifier = row.get(column, "").strip().upper()
                if identifier:
                    index[identifier].add(symbol)
            for column in ("prev_symbol", "alias_symbol"):
                for alias in row.get(column, "").split("|"):
                    normalized = strip_species_prefix(alias)
                    if normalized:
                        aliases[normalized].add(symbol)

    def human_symbol(name: str) -> str | None:
        normalized = strip_species_prefix(name)
        if normalized in approved:
            return normalized
        matches = aliases.get(normalized, set())
        return next(iter(matches)) if len(matches) == 1 else None

    groups: dict[str, dict[str, dict[str, set[str]]]] = defaultdict(
        lambda: {"9606": defaultdict(set), "10090": defaultdict(set)}
    )
    mgi_aliases: dict[str, set[str]] = defaultdict(set)
    with Path(mgi_path).expanduser().open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            taxon = row.get("NCBI Taxon ID", "").strip()
            if taxon not in {"9606", "10090"}:
                continue
            symbol = strip_species_prefix(row.get("Symbol", ""))
            entrez = row.get("EntrezGene ID", "").strip()
            member = entrez or symbol
            if not member:
                continue
            group = groups[row.get("DB Class Key", "").strip()][taxon][member]
            if taxon == "9606":
                matches = hgnc_ids.get(row.get("HGNC ID", "").strip().upper(), set()) | entrez_ids.get(entrez, set())
                canonical = next(iter(matches)) if len(matches) == 1 else None
                if not matches:
                    canonical = human_symbol(symbol)
                if canonical is not None:
                    group.add(canonical)
                    if symbol:
                        mgi_aliases[symbol].add(canonical)
            elif symbol:
                group.add(symbol)
    for alias, symbols in mgi_aliases.items():
        aliases[alias].update(symbols)

    ambiguous_mouse: set[str] = set()
    ambiguous_human: set[str] = set()
    mouse_candidates: dict[str, set[str]] = defaultdict(set)
    human_candidates: dict[str, set[str]] = defaultdict(set)
    for taxa in groups.values():
        human, mouse = taxa["9606"], taxa["10090"]
        if not human or not mouse:
            continue
        humans = set().union(*human.values())
        mice = set().union(*mouse.values())
        if len(human) != 1 or len(mouse) != 1 or len(humans) > 1 or len(mice) > 1:
            ambiguous_human.update(humans)
            ambiguous_mouse.update(mice)
        elif len(humans) == 1 and len(mice) == 1:
            human_gene, mouse_gene = next(iter(humans)), next(iter(mice))
            mouse_candidates[mouse_gene].add(human_gene)
            human_candidates[human_gene].add(mouse_gene)
    orthologs = {
        mouse: next(iter(humans))
        for mouse, humans in mouse_candidates.items()
        if len(humans) == 1
        and mouse not in ambiguous_mouse
        and next(iter(humans)) not in ambiguous_human
        and len(human_candidates[next(iter(humans))]) == 1
    }
    human_native = sorted({gene for value in human_genes if (gene := strip_species_prefix(value))})
    mouse_native = sorted({gene for value in mouse_genes if (gene := strip_species_prefix(value))})
    canonical_by_species = {
        "human": {gene: "HUMAN:" + (human_symbol(gene) or gene) for gene in human_native},
        "mouse": {
            gene: "HUMAN:" + orthologs[gene] if gene in orthologs else "MOUSE:" + gene
            for gene in mouse_native
        },
    }
    genes = sorted({gene for mapping in canonical_by_species.values() for gene in mapping.values()})
    gene_ids = {gene: index + 1 for index, gene in enumerate(genes)}
    vocabulary = {
        "mode": "ortholog_index",
        "unknown_id": 0,
        "embedding_size": len(genes) + 1,
        "genes": genes,
        "species_to_gene_id": {
            species: {native: gene_ids[gene] for native, gene in mapping.items()}
            for species, mapping in canonical_by_species.items()
        },
    }
    mapped_mouse = sum(gene in orthologs for gene in mouse_native)
    summary = {
        "human_genes": len(human_native),
        "mouse_genes": len(mouse_native),
        "canonical_genes": len(genes),
        "embedding_size": len(genes) + 1,
        "strict_orthologs": len(orthologs),
        "mapped_mouse_genes": mapped_mouse,
        "unmapped_mouse_genes": len(mouse_native) - mapped_mouse,
        "mouse_coverage": mapped_mouse / len(mouse_native) if mouse_native else 0.0,
        "shared_canonical_genes": len(set(canonical_by_species["human"].values()) & set(canonical_by_species["mouse"].values())),
        "ambiguous_human_genes": len(ambiguous_human),
        "ambiguous_mouse_genes": len(ambiguous_mouse),
    }
    return vocabulary, summary


def collect_species_genes(
    slides: Iterable[str | Path] = (),
    gene_files: Iterable[str | Path] = (),
    *,
    symbol_column: str | None = None,
) -> list[str]:
    """Collect sorted, normalized genes from backed H5AD slides and text lists."""
    genes: set[str] = set()
    for path in slides:
        import anndata as ad

        slide = ad.read_h5ad(Path(path).expanduser(), backed="r")
        try:
            genes.update(filter(None, map(strip_species_prefix, gene_names(slide, symbol_column=symbol_column))))
        finally:
            slide.file.close()
    for path in gene_files:
        with Path(path).expanduser().open(encoding="utf-8-sig") as handle:
            for line in handle:
                stripped = line.strip()
                if stripped and not stripped.startswith("#"):
                    gene = strip_species_prefix(stripped)
                    if gene:
                        genes.add(gene)
    return sorted(genes)


def write_ortholog_vocabulary(
    output_path: str | Path,
    vocabulary: dict[str, Any],
    *,
    mapping_csv_path: str | Path | None = None,
    summary_path: str | Path | None = None,
    summary: dict[str, Any] | None = None,
) -> Path:
    """Write the vocabulary JSON, optional native-gene mapping, and coverage JSON."""
    output = Path(output_path).expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(vocabulary, indent=2) + "\n", encoding="utf-8")
    if mapping_csv_path is not None:
        mapping_path = Path(mapping_csv_path).expanduser()
        mapping_path.parent.mkdir(parents=True, exist_ok=True)
        with mapping_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(("species", "native_gene", "canonical_gene", "model_gene_id"))
            for species, mapping in vocabulary["species_to_gene_id"].items():
                for native, index in sorted(mapping.items()):
                    writer.writerow((species, native, vocabulary["genes"][index - 1], index))
    if summary_path is not None:
        coverage_path = Path(summary_path).expanduser()
        coverage_path.parent.mkdir(parents=True, exist_ok=True)
        coverage_path.write_text(json.dumps(summary or {}, indent=2) + "\n", encoding="utf-8")
    return output
