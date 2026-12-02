"""Per-package releases: the tag names the package, and each plugin declares the oldest core
it works with, both in its dependencies and in its `lk.Plugin` record."""

import importlib
import importlib.util
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / ".github" / "scripts" / "release_target.py"
PLUGINS = sorted((ROOT / "plugins").glob("*/pyproject.toml"))

spec = importlib.util.spec_from_file_location("release_target", SCRIPT)
assert spec is not None and spec.loader is not None
release_target = importlib.util.module_from_spec(spec)
spec.loader.exec_module(release_target)


def _project(path: Path) -> dict:
    return tomllib.loads(path.read_text(encoding="utf-8"))["project"]


def _write(root: Path, rel: str, name: str, version: str, deps: list[str] | None = None) -> None:
    path = root / rel / "pyproject.toml"
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "[project]",
        f'name = "{name}"',
        f'version = "{version}"',
        f"dependencies = {deps or []!r}".replace("'", '"'),
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """A workspace with the core and two plugins, one of them named like a prefix of none."""

    _write(tmp_path, ".", "laplacekit", "1.2.0")
    _write(tmp_path, "plugins/gp", "laplacekit-gp", "1.1.0", ["laplacekit>=1.0,<2"])
    _write(
        tmp_path,
        "plugins/transformers",
        "laplacekit-transformers",
        "1.3.0",
        ["laplacekit>=1.2,<2", "transformers>=5.23.0"],
    )

    # A directory without a pyproject.toml is not a package.
    (tmp_path / "plugins" / "stray" / "src").mkdir(parents=True)

    return tmp_path


def test_packages_lists_the_core_and_every_plugin(repo):
    found = release_target.packages(repo)

    assert found == {
        "laplacekit": repo,
        "laplacekit-gp": repo / "plugins" / "gp",
        "laplacekit-transformers": repo / "plugins" / "transformers",
    }


def test_packages_of_this_repo_are_the_core_and_seven_plugins():
    found = release_target.packages(ROOT)

    assert len(found) == 8
    assert found["laplacekit"] == ROOT
    assert {p.parent for p in PLUGINS} == set(found.values()) - {ROOT}


@pytest.mark.parametrize(
    ("tag", "name", "rel", "version"),
    [
        ("laplacekit-1.2.0", "laplacekit", ".", "1.2.0"),
        ("laplacekit-gp-1.1.0", "laplacekit-gp", "plugins/gp", "1.1.0"),
        (
            "laplacekit-transformers-1.3.0",
            "laplacekit-transformers",
            "plugins/transformers",
            "1.3.0",
        ),
    ],
)
def test_target_reads_the_package_and_version_from_the_tag(repo, tag, name, rel, version):
    target = release_target.target(tag, repo)

    assert target == release_target.Target(name, repo / rel, version)


@pytest.mark.parametrize(
    ("tag", "message"),
    [
        ("1.2.0", "names no package"),
        ("v1.2.0", "names no package"),
        ("laplacekit-subnet-1.0.0", "names no package"),
        ("laplacekit-gp-1.2.0", "laplacekit-gp is at 1.1.0"),
        ("laplacekit-1.1.0", "laplacekit is at 1.2.0"),
        ("laplacekit-gp-", "names no package"),
    ],
)
def test_target_refuses_a_tag_that_names_no_package_or_another_version(repo, tag, message):
    with pytest.raises(ValueError, match=message):
        release_target.target(tag, repo)


def test_oldest_core_is_the_lower_bound_on_laplacekit(repo):
    assert release_target.oldest_core(repo / "plugins" / "gp") == "1.0"
    assert release_target.oldest_core(repo / "plugins" / "transformers") == "1.2"


def test_oldest_core_needs_a_lower_bound(repo):
    _write(repo, "plugins/loose", "laplacekit-loose", "1.0.0", ["laplacekit<2"])

    with pytest.raises(ValueError, match="laplacekit-loose.*lower bound"):
        release_target.oldest_core(repo / "plugins" / "loose")


def test_the_script_prints_github_outputs(repo):
    out = subprocess.run(
        [sys.executable, str(SCRIPT), "--root", str(repo), "laplacekit-gp-1.1.0"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout

    assert out.splitlines() == [
        "name=laplacekit-gp",
        "path=plugins/gp",
        "version=1.1.0",
        "oldest-core=1.0",
    ]


def test_the_script_accepts_a_bare_package_name_for_a_manual_run(repo):
    out = subprocess.run(
        [sys.executable, str(SCRIPT), "--root", str(repo), "--package", "laplacekit"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout

    assert out.splitlines() == ["name=laplacekit", "path=.", "version=1.2.0", "oldest-core="]


def test_the_script_fails_on_a_bad_tag(repo):
    done = subprocess.run(
        [sys.executable, str(SCRIPT), "--root", str(repo), "1.2.0"],
        capture_output=True,
        text=True,
    )

    assert done.returncode != 0
    assert "names no package" in done.stderr


@pytest.mark.parametrize("path", PLUGINS, ids=lambda p: p.parent.name)
def test_a_plugin_declares_the_same_core_range_twice(path):
    """`lk.health()` checks `Plugin.supports`; pip resolves the dependency. They agree."""

    deps = [d for d in _project(path)["dependencies"] if d.startswith("laplacekit")]
    package = next((path.parent / "src").iterdir()).name
    plugin = importlib.import_module(package).plugin

    assert deps == [f"laplacekit{plugin.supports}"]
