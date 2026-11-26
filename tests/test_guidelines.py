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
        for d in ("container", "code", "scripts", "kit/base"):
            (self.tmp / d).mkdir(parents=True)
        for f in ("container/Dockerfile", "container/requirements.txt", "code/run",
                  "scripts/forbidden_terms.txt", ".gitignore", "kit/base/versions.env"):
            shutil.copy(REPO / f, self.tmp / f)
        subprocess.run(["git", "init", "-q", str(self.tmp)], check=True)

    def files(self):
        subprocess.run(["git", "-C", str(self.tmp), "add", "-Af"], check=True)
        return cg.tracked(self.tmp)

    def test_clean_repo_passes(self):
        files = self.files()
        self.assertEqual(cg.check_dockerfile(self.tmp), [])
        self.assertEqual(cg.check_identity(self.tmp, files), [])
        self.assertEqual(cg.check_data(self.tmp, files), [])
        self.assertEqual(cg.check_entrypoint(self.tmp), [])
        self.assertEqual(cg.check_offline(self.tmp, files), [])

    def test_wrong_base_image(self):
        df = self.tmp / "container/Dockerfile"
        df.write_text(df.read_text().replace("FROM base-${TARGETARCH}", "FROM ubuntu:22.04"))
        self.assertTrue(cg.check_dockerfile(self.tmp))

    def test_changed_pin(self):
        df = self.tmp / "container/Dockerfile"
        df.write_text(df.read_text().replace('NUMPY_VERSION="1.26.4"', 'NUMPY_VERSION="2.0.0"'))
        (self.tmp / "kit/base/versions.env").write_text('NUMPY_VERSION="1.26.4"\n')
        self.assertTrue(cg.check_dockerfile(self.tmp))

    def test_unpinned_requirement(self):
        (self.tmp / "container/requirements.txt").write_text("scipy\n")
        self.assertTrue(cg.check_dockerfile(self.tmp))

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

    def test_entrypoint_must_print_ready(self):
        (self.tmp / "code/run").write_text("#!/usr/bin/env python3\nprint('hi')\n")
        (self.tmp / "code/run").chmod(0o755)
        self.assertTrue(cg.check_entrypoint(self.tmp))


if __name__ == "__main__":
    unittest.main()
