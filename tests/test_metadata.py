"""Package metadata: laplacekit and its plugins state the same status, and it fits the version."""

import re
import subprocess
import tomllib
from pathlib import Path

import pytest
from packaging.version import Version

ROOT = Path(__file__).resolve().parents[1]
PLUGINS = sorted((ROOT / "plugins").glob("*/pyproject.toml"))
STABLE = "Development Status :: 5 - Production/Stable"


def _project(path: Path) -> dict:
    return tomllib.loads(path.read_text(encoding="utf-8"))["project"]


def test_a_release_from_1_0_on_is_stable():
    project = _project(ROOT / "pyproject.toml")
    version = Version(project["version"])
    status = [c for c in project["classifiers"] if c.startswith("Development Status ::")]

    assert version.major >= 1 and not version.is_prerelease
    assert status == [STABLE]


@pytest.mark.parametrize("path", PLUGINS, ids=lambda p: p.parent.name)
def test_plugins_share_laplacekits_classifiers(path):
    assert _project(path).get("classifiers") == _project(ROOT / "pyproject.toml")["classifiers"]


def test_no_text_calls_laplacekit_alpha():
    """Docs, docstrings and errors that users read describe the released version."""

    files = subprocess.run(
        ["git", "ls-files", "src", "plugins/*/src/*", "docs/*.qmd", "docs/*.py", "docs/**/*.qmd"]
        + ["docs/**/*.py"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    stale = re.compile(r"(?<![\d.])0\.1a|first alpha")
    found = [f for f in files if stale.search((ROOT / f).read_text(encoding="utf-8"))]

    assert any(f.startswith("plugins/") for f in files)
    assert found == []
