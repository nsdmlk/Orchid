"""Exercise fresh-output and regeneration protections in the 04D entry point."""

import tempfile
import unittest
from pathlib import Path

from scripts.run_cliff_trap_boundary_d import check_locations, compare_tables
from src.cliff_trap_boundary_d_figures import is_true


class BoundaryDAuditTests(unittest.TestCase):
    def test_rejects_archival_output_overlap(self):
        with tempfile.TemporaryDirectory() as temp:
            parent = Path(temp)
            archive = parent / "archive"
            archive.mkdir()
            roots = {"04c": archive}
            for output in (archive, archive / "results", parent):
                with self.subTest(output=output.name), self.assertRaisesRegex(ValueError, "overlaps"):
                    check_locations(roots, output)
            fresh = parent / "04d"
            check_locations(roots, fresh)
            fresh.mkdir()
            with self.assertRaises(FileExistsError):
                check_locations(roots, fresh)

    def test_regeneration_checks_bytes_and_reports_missing_files(self):
        with tempfile.TemporaryDirectory() as temp:
            first, second = (Path(temp) / name for name in ("first", "second"))
            first.mkdir()
            second.mkdir()
            for folder, other in ((first, "2"), (second, "3")):
                (folder / "same.csv").write_text("x\n1\n", encoding="utf-8")
                (folder / "changed.csv").write_text(f"x\n{other}\n", encoding="utf-8")
            result = compare_tables(first, second, ["same.csv", "changed.csv", "missing.csv"])
            self.assertFalse(result["identical"])
            self.assertEqual(result["compared"], 2)
            self.assertEqual(result["changed"], ["changed.csv"])
            self.assertEqual(result["missing"], ["missing.csv"])

    def test_undefined_decision_is_not_false(self):
        with self.assertRaises(ValueError):
            is_true("")
        self.assertFalse(is_true("False"))
        self.assertTrue(is_true("True"))
