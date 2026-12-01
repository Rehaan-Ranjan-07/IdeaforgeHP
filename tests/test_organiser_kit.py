"""The vendored organisers' kit (organiser_kit/) must stay byte-identical to
the copy it was exported from. When ideaForge publishes the updated kit
(due 4 Dec 2026), replace the folder wholesale and regenerate PINS:

    cd organiser_kit && find . -type f | sort | xargs sha256sum

Stdlib only.
"""
import hashlib
import json
import unittest
from pathlib import Path

KIT = Path(__file__).resolve().parent.parent / "organiser_kit"

PINS = {
    "base/build.sh":
        "9f9ed4ccf905169063af157df80fc26ceb9e6dd6fad61f195e1664b9bbb50ae4",
    "base/BUILD_WITHOUT_JETSON.md":
        "249362a62faada962f1030e3626742751d5acf1eb2dde5b28dd22a1cf22d4152",
    "base/Dockerfile.jp6-base":
        "cf2357c29a7dd9f006c509a7bb41f7faac4dc22c0ff5f9df5bd02382ef3a626c",
    "base/Dockerfile.x86-twin":
        "bb6e14ae9eb2e74154e0f1f647baa871d1cc62cf7d01380dcc77ac7186d15eeb",
    "base/first_boot_check.py":
        "d48971de4752053848ad29564ff2eb5e0782575a2ae0168d6ea8ee99bd32edbc",
    "base/published.json":
        "ee298a74dcce5a17b65a4b3b4dbf8c9f43f98e4c0481c8194fe4cf1f7a9f580e",
    "base/versions.env":
        "0544cb2d3f199cc663149102ef1ad7589c75e99be6688c23d9aca20c16afa124",
    "docs/how_it_works.md":
        "9d16456c6b248289a37278b0db9d0662471869681d2fb417a70f46d753277ae5",
    "docs/platform.md":
        "c9685cee320fe0ce8f2a8bf249fce8f583cf302cf7cd8bc7334182adea8a549a",
    "EXPORTED_FROM":
        "0aef252b6e87b2b22961f77f05cf492d37a49ff237a7d0de36e31f3b63a52bf3",
    ".gitattributes":
        "9b359c71c6e340446ce93a494e76492a2c79b8ea26460ab13d53be05565b1636",
    ".gitignore":
        "2b03edbf588ca23f5b657ff033945264fdb1be97f41966563b7998db3c5cd138",
    "harness/evaluate.py":
        "2e7d6cad3466f6c5aa21551f2e70caf8fdcfef42f201cc0dab5cc0aabd21acf1",
    "harness/make_sample_data.py":
        "261eb273da976f89086d5f125a54d2dc571627339f69df41801d618b62d03a63",
    "harness/score.py":
        "01e4b2ec2b7c103ca2763559a28f33fb6fefaac722944fb2337007b365d1ab56",
    "interface/metadata.schema.json":
        "50cee059044860a2e38e47f7693c887122639115b73ad55188ffa3e556e194de",
    "interface/SPEC.md":
        "9c4be2ec00737232583596890f3f34023549461a015df397e311ace27bb85470",
    "interface/validate_output.py":
        "ddd8bd5098714efd2d8b651c4d36d9c7840cfd790e7a2c3e7897518c8fdfe7ed",
    "README.md":
        "d75065fbb868c53b4da44b587376b6d027056e2d9c376f5eb8490e84d04230d1",
    "tools/freeze.py":
        "35c7a8f2d1f932d6b9658d9dc1f605c3f30a7bc667878d2aaae4f93ce3a12675",
}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class OrganiserKitTest(unittest.TestCase):
    def test_pinned_files_are_unmodified(self):
        for rel, digest in PINS.items():
            with self.subTest(file=rel):
                self.assertTrue((KIT / rel).is_file(), f"missing {rel}")
                self.assertEqual(sha256(KIT / rel), digest,
                                 f"{rel} was edited; the kit is vendored unmodified")

    def test_no_unpinned_files(self):
        found = {p.relative_to(KIT).as_posix() for p in KIT.rglob("*") if p.is_file()}
        extra = found - set(PINS) - {"README_REPO.md"}
        self.assertFalse(extra, f"files not pinned: {sorted(extra)}")

    def test_published_base_record(self):
        rec = json.loads((KIT / "base/published.json").read_text())
        self.assertEqual(rec["image"], "uav-geoloc-base:jp6-arm64")
        self.assertEqual(len(rec["file_sha256"]), 64)


if __name__ == "__main__":
    unittest.main()
