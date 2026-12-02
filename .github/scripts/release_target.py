"""The package a release tag names, for the release and CI workflows.

laplacekit and each plugin in `plugins/` release on their own. A tag is the project name and
the version, such as `laplacekit-1.2.0` or `laplacekit-transformers-1.3.0`, and the version
must equal the one in that package's `pyproject.toml`.

Usage:
    python release_target.py TAG
    python release_target.py --package NAME

Both print `name`, `path` (relative to the root), `version` and `oldest-core` (a plugin's
lower bound on `laplacekit`, empty for the core) as `key=value` lines for `$GITHUB_OUTPUT`.
Only the standard library is used, so the script runs before any project is installed.
"""

import argparse
import re
import sys
import tomllib
from pathlib import Path
from typing import NamedTuple

CORE = "laplacekit"


class Target(NamedTuple):
    """A package to release: its project name, its directory and its version."""

    name: str
    path: Path
    version: str


def packages(root: Path) -> dict[str, Path]:
    """Map each project name in the workspace to its directory.

    Args:
        root: The repository root, which holds the core's `pyproject.toml`.

    Returns:
        The core and every directory in `plugins/` that has a `pyproject.toml`.
    """

    dirs = [root, *sorted(p.parent for p in (root / "plugins").glob("*/pyproject.toml"))]

    return {_project(d)["name"]: d for d in dirs}


def target(tag: str, root: Path) -> Target:
    """Read the package and the version from a release tag.

    Args:
        tag: The tag, `<project name>-<version>`.
        root: The repository root.

    Returns:
        The package the tag names.

    Raises:
        ValueError: The tag names no package of the workspace, or the package's
            `pyproject.toml` has another version.
    """

    found = packages(root)

    # The longest name first: `laplacekit` is a prefix of every plugin's name.
    for name in sorted(found, key=len, reverse=True):
        version = tag.removeprefix(f"{name}-")

        if version != tag and re.fullmatch(r"\d+(\.\d+)*\S*", version):
            break
    else:
        names = ", ".join(sorted(found))
        raise ValueError(
            f"tag {tag!r} names no package; tag a release as <name>-<version>, with a name "
            f"from {names}"
        )

    path = found[name]
    current = _project(path)["version"]

    if current != version:
        raise ValueError(
            f"tag {tag!r} asks for {name} {version}, but {name} is at {current}; set the "
            f"version with `make version {name} {version}` first"
        )

    return Target(name, path, version)


def oldest_core(path: Path) -> str:
    """The lower bound a plugin puts on `laplacekit`, such as `1.0` for `laplacekit>=1.0,<2`.

    Args:
        path: The plugin's directory.

    Returns:
        The version after `>=`.

    Raises:
        ValueError: The plugin does not depend on `laplacekit` with a `>=` bound.
    """

    project = _project(path)

    for dep in project.get("dependencies", []):
        match = re.fullmatch(rf"{CORE}\s*([^;\[]*)", dep.strip())

        if match:
            bound = re.search(r">=\s*([^,\s]+)", match.group(1))

            if bound:
                return bound.group(1)

    raise ValueError(f"{project['name']} needs a lower bound on {CORE}, such as {CORE}>=1.0,<2")


def _project(path: Path) -> dict:
    with open(path / "pyproject.toml", "rb") as f:
        return tomllib.load(f)["project"]


def main(argv: list[str] | None = None) -> int:
    """Print the target's `key=value` lines, or the error on stderr with exit status 1."""

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("tag", nargs="?", help="the release tag, <name>-<version>")
    parser.add_argument("--package", help="a project name, for a run without a tag")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    args = parser.parse_args(argv)

    if (args.tag is None) == (args.package is None):
        parser.error("pass a tag or --package, not both")

    root = args.root.resolve()

    try:
        if args.package is not None:
            found = packages(root)

            if args.package not in found:
                raise ValueError(f"no package {args.package!r}; one of {', '.join(sorted(found))}")

            path = found[args.package]
            chosen = Target(args.package, path, _project(path)["version"])
        else:
            chosen = target(args.tag, root)

        oldest = "" if chosen.name == CORE else oldest_core(chosen.path)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    rel = chosen.path.relative_to(root).as_posix()
    print(f"name={chosen.name}\npath={rel}\nversion={chosen.version}\noldest-core={oldest}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
