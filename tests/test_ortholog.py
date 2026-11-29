"""Strict ortholog vocabulary construction, collection, export, and CLI tests."""

import contextlib
import csv
import io
import json
import tempfile
import unittest
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

from wand import build_ortholog_vocabulary
from wand.data import GeneIdentityStore, collect_species_genes, load_ortholog_map, write_ortholog_vocabulary


def _write_tsv(path, fields, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def _human(group, symbol, entrez="", hgnc=""):
    return {
        "DB Class Key": str(group), "NCBI Taxon ID": "9606", "Symbol": symbol,
        "EntrezGene ID": entrez, "HGNC ID": hgnc,
    }


def _mouse(group, symbol, entrez=""):
    return {**_human(group, symbol, entrez), "NCBI Taxon ID": "10090"}


class OrthologMapTests(unittest.TestCase):
    """Load normalized transfer mappings independently of vocabulary construction."""

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def test_json_normalization_missing_values_and_first_valid_mapping(self):
        path = self.root / "mapping.json"
        path.write_text(json.dumps({
            " alpha ": "beta|alias", "ALPHA": "OTHER", "ENS001.2": "ENS002.3",
            "recover": "NA", "RECOVER": "gamma;alias", "": "BETA", "NA": "BETA",
            "NAN": "BETA", "EMPTY": " ", "MISSING": "nan", "NULL": None,
        }), encoding="utf-8")
        self.assertEqual(load_ortholog_map(path), {
            "ALPHA": "BETA", "ENS001": "ENS002", "RECOVER": "GAMMA",
        })

    def test_json_requires_an_object(self):
        path = self.root / "mapping.json"
        path.write_text("[]", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "must contain an object"):
            load_ortholog_map(path)

    def test_recognized_headers_are_case_insensitive_and_allow_reordered_columns(self):
        for native, source in (
            ("native_gene", "source_gene"), ("target_gene", "source_gene"),
            ("gene", "ortholog"), ("native_id", "human_symbol"),
        ):
            for delimiter, suffix in ((",", ".csv"), ("\t", ".tsv")):
                with self.subTest(native=native, suffix=suffix):
                    path = self.root / (native + suffix)
                    with path.open("w", encoding="utf-8-sig", newline="") as handle:
                        writer = csv.writer(handle, delimiter=delimiter)
                        writer.writerows([
                            ["ignored", source.upper(), native.upper()],
                            ["metadata", " source_a ", " native_a "],
                            ["metadata", "SOURCE_B", "NATIVE_A"],
                            ["metadata", "NA", "SKIP"],
                            ["metadata", "source_b", "native_b"],
                        ])
                    self.assertEqual(load_ortholog_map(path), {
                        "NATIVE_A": "SOURCE_A", "NATIVE_B": "SOURCE_B",
                    })

    def test_headerless_tables_keep_first_row_and_use_first_two_columns(self):
        for delimiter, suffix in ((",", ".csv"), ("\t", ".tsv")):
            with self.subTest(suffix=suffix):
                path = self.root / ("headerless" + suffix)
                with path.open("w", encoding="utf-8", newline="") as handle:
                    writer = csv.writer(handle, delimiter=delimiter)
                    writer.writerows([
                        ["native_a", "source_a", "unused"],
                        ["native_b", "source_b", "unused"],
                        ["native_c", "source_c", "unused"],
                    ])
                self.assertEqual(load_ortholog_map(path), {
                    "NATIVE_A": "SOURCE_A", "NATIVE_B": "SOURCE_B", "NATIVE_C": "SOURCE_C",
                })
                path.write_text("solo" + delimiter + "source\n", encoding="utf-8")
                self.assertEqual(load_ortholog_map(path), {"SOLO": "SOURCE"})

    def test_unrecognized_header_uses_first_two_columns(self):
        path = self.root / "mapping.csv"
        path.write_text("column_one,column_two\nA,SRC1\nB,SRC2\n", encoding="utf-8")
        self.assertEqual(load_ortholog_map(path), {"A": "SRC1", "B": "SRC2"})

    def test_headerless_identifiers_of_different_lengths_preserve_first_mapping(self):
        for delimiter, suffix in ((",", ".csv"), ("\t", ".tsv")):
            for pairs in (
                [("ENSG00000000001", "TP53"), ("G2", "B")],
                [("A", "B"), ("NATIVE_TWO", "SOURCE_TWO")],
            ):
                with self.subTest(suffix=suffix, pairs=pairs):
                    path = self.root / ("variable_lengths" + suffix)
                    with path.open("w", encoding="utf-8", newline="") as handle:
                        csv.writer(handle, delimiter=delimiter).writerows(pairs)
                    self.assertEqual(load_ortholog_map(path), dict(pairs))

    def test_empty_files_and_invalid_table_values(self):
        for text in ("", "native_gene,source_gene\n", "native_gene,source_gene\n,ALPHA\nNA,BETA\nA,nan\nB,\n"):
            with self.subTest(text=text):
                path = self.root / "mapping.csv"
                path.write_text(text, encoding="utf-8")
                self.assertEqual(load_ortholog_map(path), {})


class OrthologVocabularyTests(unittest.TestCase):
    """Verify HGNC resolution and conservative MGI one-to-one mapping."""

    def setUp(self):
        """Create small public-format HGNC and MGI fixture tables."""
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.hgnc = self.root / "hgnc_complete_set.txt"
        self.mgi = self.root / "HOM_MouseHumanSequence.rpt"
        self.hgnc_rows = [
            {"symbol": "ALPHA", "status": "Approved", "hgnc_id": "HGNC:1", "entrez_id": "1", "prev_symbol": "OLD_A|FORMER_A", "alias_symbol": "ALIAS_A|SHARED"},
            {"symbol": "BETA", "status": "Approved", "hgnc_id": "HGNC:2", "entrez_id": "2", "prev_symbol": "OLD_B", "alias_symbol": "ALIAS_B|SHARED|ALPHA"},
            {"symbol": "GAMMA", "status": "Approved", "hgnc_id": "HGNC:3", "entrez_id": "3", "prev_symbol": "", "alias_symbol": "ALIAS_G"},
            {"symbol": "RETIRED", "status": "Entry Withdrawn", "hgnc_id": "HGNC:4", "entrez_id": "4", "prev_symbol": "", "alias_symbol": "ALIAS_R"},
            {"symbol": "", "status": "Approved", "hgnc_id": "HGNC:5", "entrez_id": "5", "prev_symbol": "", "alias_symbol": "EMPTY_ALIAS"},
        ]

    def _build(self, human_genes=(), mouse_genes=(), rows=()):
        _write_tsv(self.hgnc, ["symbol", "status", "hgnc_id", "entrez_id", "prev_symbol", "alias_symbol"], self.hgnc_rows)
        _write_tsv(self.mgi, ["DB Class Key", "NCBI Taxon ID", "Symbol", "EntrezGene ID", "HGNC ID"], rows)
        return build_ortholog_vocabulary(human_genes, mouse_genes, mgi_path=self.mgi, hgnc_path=self.hgnc)

    @staticmethod
    def _canonical(vocabulary, species, native):
        return vocabulary["genes"][vocabulary["species_to_gene_id"][species][native] - 1]

    def test_hgnc_approved_symbols_unique_aliases_and_normalization(self):
        """Approved symbols win over aliases; ambiguous and withdrawn aliases stay native."""
        vocabulary, summary = self._build([
            " human:old_a ", "FORMER_A", "alias_a", "alpha", "ALIAS_B", "SHARED",
            "ALIAS_R", "RETIRED", "EMPTY_ALIAS", "ENSX.2", "", " HUMAN: ", "|empty",
        ])
        mapping = vocabulary["species_to_gene_id"]["human"]
        for alias in ("OLD_A", "FORMER_A", "ALIAS_A", "ALPHA"):
            self.assertEqual(self._canonical(vocabulary, "human", alias), "HUMAN:ALPHA")
        self.assertEqual(self._canonical(vocabulary, "human", "ALIAS_B"), "HUMAN:BETA")
        for native in ("SHARED", "ALIAS_R", "RETIRED", "EMPTY_ALIAS", "ENSX"):
            self.assertEqual(self._canonical(vocabulary, "human", native), "HUMAN:" + native)
        self.assertNotIn("", mapping)
        self.assertEqual(summary["human_genes"], 10)
        self.assertEqual(summary["mouse_coverage"], 0.0)
        self.assertEqual(set(vocabulary), {"mode", "unknown_id", "embedding_size", "genes", "species_to_gene_id"})
        self.assertEqual(vocabulary["mode"], "ortholog_index")
        self.assertEqual(vocabulary["unknown_id"], 0)
        self.assertEqual(vocabulary["genes"], sorted(set(vocabulary["genes"])))
        self.assertEqual(vocabulary["embedding_size"], len(vocabulary["genes"]) + 1)

    def test_mgi_hgnc_id_entrez_and_symbol_resolution_and_alias_registration(self):
        """Resolve IDs before symbols and register MGI symbols as input aliases."""
        rows = [
            _human(1, "MgiFormerA", "1", "hgnc:1"), _mouse(1, "Mouse_a", "101"),
            _human(2, "MgiFormerB", "2"), _mouse(2, "Mouse_b", "102"),
            _human(3, "alias_g", "999", "HGNC:999"), _mouse(3, "Mouse_g", "103"),
            {**_mouse(1, "IGNORED"), "NCBI Taxon ID": "10116"},
            _human(4, "ALPHA", "1"),
        ]
        vocabulary, summary = self._build(["MgiFormerA", "MgiFormerB", "ALIAS_G"], ["MOUSE:Mouse_a", "Mouse_b", "Mouse_g", "Unmapped", ""], rows)
        for human_native, mouse_native, canonical in (("MGIFORMERA", "MOUSE_A", "ALPHA"), ("MGIFORMERB", "MOUSE_B", "BETA"), ("ALIAS_G", "MOUSE_G", "GAMMA")):
            self.assertEqual(self._canonical(vocabulary, "human", human_native), "HUMAN:" + canonical)
            self.assertEqual(vocabulary["species_to_gene_id"]["human"][human_native], vocabulary["species_to_gene_id"]["mouse"][mouse_native])
        self.assertEqual(self._canonical(vocabulary, "mouse", "UNMAPPED"), "MOUSE:UNMAPPED")
        self.assertEqual(summary["strict_orthologs"], 3)
        self.assertEqual(summary["mapped_mouse_genes"], 3)
        self.assertEqual(summary["unmapped_mouse_genes"], 1)
        self.assertEqual(summary["mouse_coverage"], 0.75)
        self.assertEqual(summary["shared_canonical_genes"], 3)

    def test_conflicting_identifiers_never_fall_back_to_symbol(self):
        """A non-unique HGNC/Entrez union blocks an otherwise approved symbol."""
        vocabulary, _ = self._build(["ALPHA", "CONFLICT"], ["M"], [
            _human(1, "ALPHA", "2", "HGNC:1"), _mouse(1, "M"),
        ])
        self.assertEqual(self._canonical(vocabulary, "mouse", "M"), "MOUSE:M")
        self.assertEqual(self._canonical(vocabulary, "human", "CONFLICT"), "HUMAN:CONFLICT")

    def test_duplicate_identifier_matches_are_ambiguous(self):
        """A reused HGNC identifier does not select an arbitrary approved symbol."""
        self.hgnc_rows[1]["hgnc_id"] = "HGNC:1"
        vocabulary, _ = self._build(["ALPHA"], ["M"], [_human(1, "ALPHA", hgnc="HGNC:1"), _mouse(1, "M")])
        self.assertEqual(self._canonical(vocabulary, "mouse", "M"), "MOUSE:M")

    def test_multi_member_groups_block_pairs_on_both_sides(self):
        """Both paralog directions exclude identities even when another group is one-to-one."""
        vocabulary, summary = self._build(["ALPHA", "BETA", "GAMMA"], ["M", "N", "P", "Q"], [
            _human(1, "ALPHA", "1"), _human(1, "BETA", "2"), _mouse(1, "M", "101"),
            _human(2, "ALPHA", "1"), _mouse(2, "N", "102"),
            _human(3, "GAMMA", "3"), _mouse(3, "P", "103"), _mouse(3, "Q", "104"),
            _human(4, "BETA", "2"), _mouse(4, "M", "101"),
        ])
        for mouse in ("M", "N", "P", "Q"):
            self.assertEqual(self._canonical(vocabulary, "mouse", mouse), "MOUSE:" + mouse)
        self.assertEqual(summary["ambiguous_human_genes"], 3)
        self.assertEqual(summary["ambiguous_mouse_genes"], 3)
        self.assertEqual(summary["mapped_mouse_genes"], 0)

    def test_unresolved_human_members_still_count_toward_group_size(self):
        """Dropping unresolved members must not make a paralog group appear one-to-one."""
        vocabulary, summary = self._build(["ALPHA"], ["M", "N"], [
            _human(1, "ALPHA", "1"), _human(1, "UNKNOWN", "999"), _mouse(1, "M"),
            _human(2, "ALPHA", "1"), _mouse(2, "N"),
        ])
        self.assertEqual(summary["ambiguous_human_genes"], 1)
        for mouse in ("M", "N"):
            self.assertEqual(self._canonical(vocabulary, "mouse", mouse), "MOUSE:" + mouse)

    def test_duplicate_members_are_deduplicated_by_entrez_or_symbol(self):
        """Repeated report rows count as one member, including rows without Entrez IDs."""
        rows = [
            _human(1, "ALPHA", "1"), _human(1, "OLD_A", "1"),
            _mouse(1, "M", "101"), _mouse(1, "m", "101"),
            _human(2, "BETA"), _human(2, "BETA"), _mouse(2, "N"), _mouse(2, "N"),
        ]
        vocabulary, summary = self._build(["ALPHA", "BETA"], ["M", "N"], rows)
        self.assertEqual(summary["strict_orthologs"], 2)
        self.assertEqual(self._canonical(vocabulary, "mouse", "M"), "HUMAN:ALPHA")
        self.assertEqual(self._canonical(vocabulary, "mouse", "N"), "HUMAN:BETA")

    def test_pairs_must_be_unique_across_groups_in_both_directions(self):
        """Independent one-to-one groups cannot create a global many-to-many mapping."""
        vocabulary, _ = self._build(["ALPHA", "BETA", "GAMMA"], ["M", "N", "P"], [
            _human(1, "ALPHA"), _mouse(1, "M"), _human(2, "BETA"), _mouse(2, "M"),
            _human(3, "GAMMA"), _mouse(3, "N"), _human(4, "GAMMA"), _mouse(4, "P"),
        ])
        for mouse in ("M", "N", "P"):
            self.assertEqual(self._canonical(vocabulary, "mouse", mouse), "MOUSE:" + mouse)

    def test_conflicting_mgi_aliases_and_row_order_are_deterministic(self):
        """Register all MGI aliases before native mapping without order-based selection."""
        rows = [_human(1, "RENAMED", "1"), _mouse(1, "M"), _human(2, "RENAMED", "2"), _mouse(2, "N")]
        first, _ = self._build(["RENAMED"], ["M", "N"], rows)
        second, _ = self._build(["RENAMED"], ["M", "N"], reversed(rows))
        self.assertEqual(first, second)
        self.assertEqual(self._canonical(first, "human", "RENAMED"), "HUMAN:RENAMED")

    def test_empty_inputs_have_only_unknown_embedding(self):
        """Empty symbols do not consume vocabulary entries or divide coverage by zero."""
        vocabulary, summary = self._build(["", "human:"], ["mouse:", " "])
        self.assertEqual(vocabulary["genes"], [])
        self.assertEqual(vocabulary["embedding_size"], 1)
        self.assertEqual(vocabulary["species_to_gene_id"], {"human": {}, "mouse": {}})
        self.assertEqual(summary["mouse_coverage"], 0.0)

    def test_json_csv_summary_export_and_identity_round_trip(self):
        """JSON and CSV preserve IDs shared by human aliases and mouse orthologs."""
        vocabulary, summary = self._build(["OLD_A", "BETA"], ["M", "NATIVE"], [_human(1, "ALPHA", "1"), _mouse(1, "M")])
        output = self.root / "nested" / "vocabulary.json"
        mapping = self.root / "csv" / "mapping.csv"
        coverage = self.root / "summary" / "coverage.json"
        self.assertEqual(write_ortholog_vocabulary(output, vocabulary, mapping_csv_path=mapping, summary_path=coverage, summary=summary), output)
        self.assertEqual(json.loads(output.read_text()), vocabulary)
        self.assertIn('\n  "mode"', output.read_text())
        self.assertEqual(json.loads(coverage.read_text()), summary)
        with mapping.open(newline="") as handle:
            reader = csv.DictReader(handle)
            self.assertEqual(reader.fieldnames, ["species", "native_gene", "canonical_gene", "model_gene_id"])
            rows = list(reader)
        self.assertEqual(len(rows), 4)
        for row in rows:
            self.assertEqual(row["canonical_gene"], vocabulary["genes"][int(row["model_gene_id"]) - 1])
        human = GeneIdentityStore.from_json(output, species="human")
        mouse = GeneIdentityStore.from_json(output, species="mouse")
        self.assertEqual(human.encode("HUMAN:old_a"), mouse.encode("MOUSE:m"))
        self.assertNotEqual(human.encode("BETA"), mouse.encode("NATIVE"))
        self.assertEqual(human.embedding_size, mouse.embedding_size)
        self.assertEqual(human.encode("UNKNOWN"), 0)
        self.assertEqual(mouse.encode("UNKNOWN"), 0)

    def test_cli_collects_inputs_and_writes_all_outputs(self):
        """The public CLI writes the same summary it prints to stdout."""
        from wand.cli import ortholog_vocab_main

        self._build(rows=[_human(1, "ALPHA", "1"), _mouse(1, "M")])
        human_file, mouse_file = self.root / "human.txt", self.root / "mouse.txt"
        human_file.write_text("# human genes\nOLD_A\n", encoding="utf-8")
        mouse_file.write_text("M\n", encoding="utf-8")
        output, mapping, summary_path = self.root / "vocab.json", self.root / "map.csv", self.root / "summary.json"
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            ortholog_vocab_main([
                "--human-genes-file", str(human_file), "--mouse-genes-file", str(mouse_file),
                "--mgi", str(self.mgi), "--hgnc", str(self.hgnc), "--output", str(output),
                "--mapping-csv", str(mapping), "--summary-json", str(summary_path),
            ])
        self.assertEqual(json.loads(stdout.getvalue()), json.loads(summary_path.read_text()))
        self.assertEqual(json.loads(output.read_text())["genes"], ["HUMAN:ALPHA"])
        self.assertTrue(mapping.exists())

    def test_cli_rejects_inputs_without_any_genes(self):
        """The CLI refuses both absent inputs and lists containing only comments."""
        from wand.cli import ortholog_vocab_main

        self._build()
        empty = self.root / "empty.txt"
        empty.write_text("# no genes\n \n", encoding="utf-8")
        for extra in ([], ["--human-genes-file", str(empty)]):
            with self.subTest(extra=extra), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                ortholog_vocab_main(["--mgi", str(self.mgi), "--hgnc", str(self.hgnc), "--output", str(self.root / "missing.json"), *extra])
        self.assertFalse((self.root / "missing.json").exists())

    def test_cli_combines_multiple_slides_symbol_columns_and_lists(self):
        """Read gene symbols from backed slide metadata together with a text list."""
        from wand.cli import ortholog_vocab_main

        self._build(rows=[_human(1, "ALPHA", "1"), _mouse(1, "M")])
        slide_paths = [self.root / f"slide_{index}.h5ad" for index in range(3)]
        for path, symbols in zip(slide_paths, (["OLD_A"], ["BETA"], ["M"])):
            slide = ad.AnnData(np.ones((2, 1)), var=pd.DataFrame({"symbol": symbols}, index=["id"]))
            slide.write_h5ad(path)
        genes_file = self.root / "human.txt"
        genes_file.write_text("ALIAS_A\nEXTRA\n", encoding="utf-8")
        output = self.root / "vocabulary.json"
        with contextlib.redirect_stdout(io.StringIO()) as stdout:
            ortholog_vocab_main([
                "--human-slides", str(slide_paths[0]), str(slide_paths[1]),
                "--mouse-slides", str(slide_paths[2]), "--symbol-column", "symbol",
                "--human-genes-file", str(genes_file), "--mgi", str(self.mgi),
                "--hgnc", str(self.hgnc), "--output", str(output),
            ])
        vocabulary = json.loads(output.read_text())
        self.assertEqual(set(vocabulary["species_to_gene_id"]["human"]), {"OLD_A", "ALIAS_A", "BETA", "EXTRA"})
        self.assertEqual(vocabulary["genes"], ["HUMAN:ALPHA", "HUMAN:BETA", "HUMAN:EXTRA"])
        self.assertEqual(json.loads(stdout.getvalue())["mouse_coverage"], 1.0)

    def test_cli_accepts_human_only_or_mouse_only_inputs(self):
        """A vocabulary may contain genes collected from either single species."""
        from wand.cli import ortholog_vocab_main

        self._build(rows=[_human(1, "ALPHA", "1"), _mouse(1, "M")])
        for species, gene in (("human", "OLD_A"), ("mouse", "M")):
            with self.subTest(species=species):
                genes_file = self.root / f"{species}.txt"
                genes_file.write_text(gene + "\n", encoding="utf-8")
                output = self.root / f"{species}.json"
                with contextlib.redirect_stdout(io.StringIO()):
                    ortholog_vocab_main([
                        f"--{species}-genes-file", str(genes_file), "--mgi", str(self.mgi),
                        "--hgnc", str(self.hgnc), "--output", str(output),
                    ])
                vocabulary = json.loads(output.read_text())
                self.assertEqual(vocabulary["genes"], ["HUMAN:ALPHA"])
                self.assertEqual(len(vocabulary["species_to_gene_id"][species]), 1)
                other = "mouse" if species == "human" else "human"
                self.assertEqual(vocabulary["species_to_gene_id"][other], {})


class SpeciesGeneCollectionTests(unittest.TestCase):
    """Collect genes without loading slide matrices or leaking backed file handles."""

    def test_text_and_backed_h5ad_collection(self):
        """Merge slide names, explicit symbol columns, and text lists deterministically."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            slide_path, gene_file = root / "slide.h5ad", root / "genes.txt"
            slide = ad.AnnData(np.ones((2, 3)), var=pd.DataFrame({"symbol": ["human:Alpha", "beta", ""]}, index=["id1", "id2", "id3"]))
            slide.write_h5ad(slide_path)
            gene_file.write_text("\ufeff# genes\n\n mouse:Gamma \nBETA\n # ignored\nhuman:\n", encoding="utf-8")
            self.assertEqual(collect_species_genes([slide_path], [gene_file], symbol_column="symbol"), ["ALPHA", "BETA", "GAMMA"])
            self.assertEqual(collect_species_genes([slide_path]), ["ID1", "ID2", "ID3"])
            self.assertEqual(collect_species_genes(), [])


if __name__ == "__main__":
    unittest.main()
