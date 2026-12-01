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

    # --- frozen/: only the generated hashes are committed, never the images ---
    META = {"solution_sha256": "a" * 64, "image_digest": "sha256:" + "b" * 64, "base_chain_id": "sha256:" + "c" * 64,
            "storage_bytes": {"total": 1}, "team": "5624"}

    def write_freeze(self, meta=None, value=None):
        import hashlib
        import json
        (self.tmp / "frozen").mkdir(exist_ok=True)
        body = json.dumps(self.META if meta is None else meta, indent=1, sort_keys=True) + "\n"
        (self.tmp / "frozen/freeze.json").write_text(body)
        (self.tmp / "frozen/FREEZE_VALUE.txt").write_text((value or hashlib.sha256(body.encode()).hexdigest()) + "\n")

    def test_frozen_hashes_may_be_committed(self):
        self.write_freeze()
        self.assertEqual(cg.check_entry(self.tmp, self.files()), [])

    def test_frozen_images_and_solution_are_rejected(self):
        self.write_freeze()
        for name in ("image.tar", "solution.tar", "preprocess_image.tar", "notes.txt"):
            (self.tmp / "frozen" / name).write_bytes(b"x")
        errs = cg.check_entry(self.tmp, self.files())
        self.assertEqual(len(errs), 4, errs)
        self.assertTrue(all("never the images" in e for e in errs))

    def test_frozen_value_must_match_freeze_json(self):
        self.write_freeze(value="0" * 64)
        errs = cg.check_entry(self.tmp, self.files())
        self.assertEqual(len(errs), 1)
        self.assertIn("not the sha256", errs[0])

    def test_frozen_files_come_together(self):
        self.write_freeze()
        (self.tmp / "frozen/FREEZE_VALUE.txt").unlink()
        self.assertTrue(any("together" in e for e in cg.check_entry(self.tmp, self.files())))

    def test_frozen_json_must_be_well_formed(self):
        self.write_freeze()
        (self.tmp / "frozen/freeze.json").write_text("{not json")
        self.assertTrue(any("not valid JSON" in e for e in cg.check_entry(self.tmp, self.files())))
        self.write_freeze(meta={"team": "5624"})
        self.assertEqual(len(cg.check_entry(self.tmp, self.files())), 4)     # the four required keys are missing

    def test_gitignore_keeps_images_out_but_lets_the_hashes_in(self):
        import subprocess
        self.write_freeze()
        for name in ("image.tar", "solution.tar"):
            (self.tmp / "frozen" / name).write_bytes(b"x")
        subprocess.run(["git", "-C", str(self.tmp), "add", "-A"], check=True)      # no -f: the copied .gitignore applies
        tracked = set(cg.tracked(self.tmp))
        self.assertIn("frozen/freeze.json", tracked)
        self.assertIn("frozen/FREEZE_VALUE.txt", tracked)
        self.assertNotIn("frozen/image.tar", tracked)
        self.assertNotIn("frozen/solution.tar", tracked)
        out = subprocess.run(["git", "-C", str(self.tmp), "check-ignore", "frozen/image.tar"], capture_output=True, text=True)
        self.assertEqual(out.returncode, 0)


if __name__ == "__main__":
    unittest.main()
