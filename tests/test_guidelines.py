"""Tests that the guideline checks catch violations. Run: python3 -m unittest discover tests"""
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))
import check_guidelines as cg  # noqa: E402


class Checks(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)
        for d in ("code", "scripts"):
            (self.tmp / d).mkdir(parents=True)
        for f in ("scripts/forbidden_terms.txt", ".gitignore"):
            shutil.copy(REPO / f, self.tmp / f)
        subprocess.run(["git", "init", "-q", str(self.tmp)], check=True)

    def files(self):
        subprocess.run(["git", "-C", str(self.tmp), "add", "-Af"], check=True)
        return cg.tracked(self.tmp)

    def test_clean_repo_passes(self):
        files = self.files()
        self.assertEqual(cg.check_identity(self.tmp, files), [])
        self.assertEqual(cg.check_data(self.tmp, files), [])
        self.assertEqual(cg.check_offline(self.tmp, files), [])
    def test_identity_leak(self):
        (self.tmp / "code/notes.py").write_text("# built at " + "IIT " + "Bom" + "bay\n")
        self.assertTrue(cg.check_identity(self.tmp, self.files()))

    def test_data_committed(self):
        (self.tmp / "frame.png").write_bytes(b"x")
        (self.tmp / "metadata.csv").write_text("lat_gtruth\n1\n")
        self.assertEqual(len(cg.check_data(self.tmp, self.files())), 2)

    def test_network_use(self):
        (self.tmp / "code/net.py").write_text("import requests\n")
        self.assertTrue(cg.check_offline(self.tmp, self.files()))

    def test_entry_missing_run(self):
        (self.tmp / "code/util.py").write_text("x = 1\n")
        self.assertTrue(cg.check_entry(self.tmp, self.files()))

    def test_entry_not_executable(self):
        (self.tmp / "code/run").write_text("#!/bin/sh\n")
        (self.tmp / "code/run").chmod(0o644)
        self.assertEqual(len(cg.check_entry(self.tmp, self.files())), 1)

    def test_entry_ok_and_preprocess_checked(self):
        for n in ("run", "preprocess"):
            (self.tmp / "code" / n).write_text("#!/bin/sh\n")
            (self.tmp / "code" / n).chmod(0o755)
        self.assertEqual(cg.check_entry(self.tmp, self.files()), [])
        (self.tmp / "code/preprocess").chmod(0o644)
        self.assertEqual(len(cg.check_entry(self.tmp, self.files())), 1)

    def test_extensionless_entry_gets_offline_check(self):
        (self.tmp / "code/run").write_text("#!/bin/sh\ncurl http://x\n")
        self.assertTrue(cg.check_offline(self.tmp, self.files()))

    def test_frozen_tracked(self):
        (self.tmp / "frozen").mkdir()
        (self.tmp / "frozen/freeze.json").write_text("{}")
        self.assertTrue(cg.check_entry(self.tmp, self.files()))


if __name__ == "__main__":
    unittest.main()
