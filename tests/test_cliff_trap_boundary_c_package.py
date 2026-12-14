"""Verify portable ZIP paths and cryptographic validation."""

from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile

from scripts.package_cliff_trap_boundary_c import INVENTORY, _entry, _portable, _sha, verify_zip


class CliffTrapCReviewTests(unittest.TestCase):
    def test_rejects_nonportable_paths(self):
        for name in ("/etc/file", "../file", "x/../file", "x//file", "x\\file", "c:drive", "./file", "x/"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                _portable(name)

    def test_inventory_checks_content_even_when_archive_crc_is_valid(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "review.zip"
            label, original = "analysis/summary.csv", b"blocks,n\n20,120\n"
            inventory = f"{_sha(original)}  {label}\n".encode()
            for data in (original, b"other data"):
                with ZipFile(path, mode="w") as archive:
                    _entry(archive, label, data)
                    _entry(archive, INVENTORY, inventory)
                if data == original:
                    self.assertTrue(verify_zip(path, {label})["crc_pass"])
                else:
                    with self.assertRaisesRegex(ValueError, "SHA-256"):
                        verify_zip(path, {label})
