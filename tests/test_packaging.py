"""Packaging metadata, manifest integrity, and release-workflow security tests.

Guards the PyPI surface built by `python -m build` + `twine check`:
version sync, readme/package-data coherence, console-script target,
least-privilege workflow permissions, SHA-pinned actions, and
no script injection via `${{ github.* }}` interpolation in `run:` blocks.
"""

from __future__ import annotations

import re
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
PY_ROOT = REPO_ROOT / "python"
if str(PY_ROOT) not in sys.path:
    sys.path.insert(0, str(PY_ROOT))

import freesilicon_twin as fst  # noqa: E402
from freesilicon_twin import cli as twin_cli  # noqa: E402


def _load_project() -> dict:
    import tomllib

    with open(REPO_ROOT / "pyproject.toml", "rb") as fh:
        return tomllib.load(fh)


class TestPackagingMetadata(unittest.TestCase):
    def test_version_sync(self) -> None:
        proj = _load_project()["project"]
        self.assertEqual(proj["version"], fst.__version__)

    def test_core_metadata(self) -> None:
        proj = _load_project()["project"]
        self.assertEqual(proj["name"], "freesilicon-twin")
        self.assertTrue(proj["description"].strip())
        self.assertIn("3.10", proj["requires-python"])
        self.assertEqual(proj["dependencies"], [])  # zero runtime deps, as documented
        self.assertTrue(proj["classifiers"])
        for key in ("Homepage", "Repository", "Issues"):
            self.assertTrue(
                proj["urls"][key].startswith("https://github.com/freesilicon/"),
                f"{key} must be the public repo: {proj['urls'][key]!r}",
            )

    def test_readme_references_exist(self) -> None:
        proj = _load_project()["project"]
        readme = proj["readme"]
        self.assertEqual(readme["file"], "twin/README.md")
        self.assertEqual(readme["content-type"], "text/markdown")
        self.assertTrue((REPO_ROOT / readme["file"]).is_file())
        twin_readme = (REPO_ROOT / readme["file"]).read_text(encoding="utf-8")
        self.assertIn("pip install freesilicon-twin", twin_readme)
        self.assertIn("score_kernel", twin_readme)

    def test_console_script_target_resolves(self) -> None:
        scripts = _load_project()["project"]["scripts"]
        self.assertEqual(scripts, {"freesilicon-twin": "freesilicon_twin.cli:main"})
        self.assertTrue(callable(twin_cli.main))

    def test_public_exports_documented(self) -> None:
        exported = set(fst.__all__) - {"__version__"}
        documented = {
            "score_kernel",
            "score_completion",
            "list_targets",
            "load_profile",
            "SolarReceipt",
            "SCHEMA_VERSION",
            "validate_verdict",
            "verify_sol_receipt",
            "discover_adapters",
            "register_adapter",
        }
        self.assertEqual(exported, documented)
        root_readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        for name in sorted(exported):
            self.assertIn(name, root_readme, f"{name} missing from root README exports list")

    def test_package_data_patterns_match_files(self) -> None:
        pkg_data = _load_project()["tool"]["setuptools"]["package-data"]["freesilicon_twin"]
        data_root = PY_ROOT / "freesilicon_twin" / "data"
        self.assertIn("data/*.json", pkg_data)
        self.assertTrue(list(data_root.glob("*.json")), "missing data/*.json payload")
        self.assertTrue(list(data_root.glob("profiles/*.json")))
        self.assertTrue(list(data_root.glob("receipts/*.json")))

    def test_manifest_integrity(self) -> None:
        manifest = (REPO_ROOT / "MANIFEST.in").read_text(encoding="utf-8")
        for required in (
            "include README.md pyproject.toml LICENSE",
            "include twin/README.md",
            "recursive-include python/freesilicon_twin/data *.json",
            "global-exclude *.pyc",
            "global-exclude __pycache__",
        ):
            self.assertIn(required, manifest)
        for referenced in ("README.md", "pyproject.toml", "LICENSE", "twin/README.md"):
            self.assertTrue((REPO_ROOT / referenced).is_file(), f"missing {referenced}")


class TestReleaseWorkflowSecurity(unittest.TestCase):
    def _workflow(self, name: str) -> str:
        return (REPO_ROOT / ".github" / "workflows" / name).read_text(encoding="utf-8")

    def test_least_privilege_and_oidc_scoping(self) -> None:
        ci = self._workflow("ci.yml")
        release = self._workflow("release-pypi.yml")
        self.assertIn("permissions:\n  contents: read", ci)
        self.assertIn("permissions:\n  contents: read", release)
        # id-token: write exactly once, only in the release publish job.
        combined = ci + release
        granted = re.findall(r"(?m)^\s*id-token:\s*write\s*$", combined)
        self.assertEqual(len(granted), 1)
        self.assertIn("environment: pypi", release)
        self.assertIn("startsWith(github.ref, 'refs/tags/v')", release)

    def test_actions_sha_pinned_and_no_unsafe_triggers(self) -> None:
        for name in ("ci.yml", "release-pypi.yml"):
            text = self._workflow(name)
            uses = re.findall(r"uses:\s*([^\s#]+)", text)
            self.assertTrue(uses, f"no uses: entries in {name}")
            for ref in uses:
                self.assertTrue(
                    re.search(r"@[0-9a-f]{40}$", ref),
                    f"unpinned action {ref!r} in {name}; pin to a full commit SHA",
                )
            for dangerous in ("pull_request_target", "workflow_run", "issue_comment"):
                self.assertNotIn(dangerous, text)

    def test_no_github_context_interpolation_in_run_blocks(self) -> None:
        release = self._workflow("release-pypi.yml")
        ci = self._workflow("ci.yml")
        for text in (ci, release):
            self.assertNotIn("${{ github.workspace }}", text)
            self.assertNotIn("${{ github.head_ref }}", text)
            self.assertNotIn("${{ github.event.pr", text)
            self.assertNotIn("${{ github.event.issue", text)
            self.assertNotIn("${{ github.event.pull_request.", text)
        self.assertIn("$GITHUB_WORKSPACE", release)

    def test_publish_gates_and_credential_hardening(self) -> None:
        release = self._workflow("release-pypi.yml")
        self.assertIn("Validate tag matches package version", release)
        self.assertIn("persist-credentials: false", release)
        self.assertIn("twine check --strict dist/*", release)
        # Manual dispatch must never publish.
        self.assertIn("workflow_dispatch runs are", release)
        self.assertIn("github.event_name == 'push'", release)


class TestBuiltArtifacts(unittest.TestCase):
    """Contamination checks; run only when `python -m build` output exists."""

    def test_wheel_contains_no_tests_or_vcs_files(self) -> None:
        import zipfile

        wheels = sorted((REPO_ROOT / "dist").glob("*.whl")) if (REPO_ROOT / "dist").is_dir() else []
        if not wheels:
            self.skipTest("dist/*.whl not built (run python -m build first)")
        would_skip = False
        for wheel in wheels:
            with zipfile.ZipFile(wheel) as zf:
                names = zf.namelist()
                for bad in ("tests/", "__pycache__", ".pyc", ".git/"):
                    self.assertFalse(
                        any(bad in n for n in names),
                        f"{bad!r} leaked into {wheel.name}",
                    )
                self.assertTrue(any(n.endswith(".dist-info/entry_points.txt") for n in names))
                self.assertTrue(any(n.endswith(".dist-info/METADATA") for n in names))
        self.assertFalse(would_skip)


if __name__ == "__main__":
    unittest.main()
