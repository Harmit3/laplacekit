"""Package metadata: laplacekit and its plugins state the same status, and it fits the version."""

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
