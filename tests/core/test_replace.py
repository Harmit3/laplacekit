import subprocess
from pathlib import Path

import pytest
import torch
from torch import Tensor
from torch.func import grad

import laplacekit as lk
from laplacekit import core
from laplacekit.core import pytree, static

ROOT = Path(__file__).resolve().parents[2]


@pytree
class Pair:
    a: Tensor
    name: str = static(default="pair")


class Tagged:
    """Not a dataclass: only its own `__replace__` makes copies."""

    def __init__(self, tag: str) -> None:
        self.tag = tag

    def __replace__(self, /, **changes: str) -> "Tagged":
        return Tagged(changes.get("tag", self.tag) + "!")


def test_lk_and_core_share_replace():
    assert lk.replace is core.replace


def test_replace_makes_a_new_dataclass():
    old = Pair(torch.tensor(1.0))
    new = lk.replace(old, a=torch.tensor(2.0))

    assert type(new) is Pair
    assert new.a.item() == 2.0
    assert new.name == "pair"
    assert old.a.item() == 1.0


def test_replace_runs_the_objects_own_replace():
    assert lk.replace(Tagged("x"), tag="y").tag == "y!"


def test_replace_runs_gaussians_own_replace():
    learned = lk.Gaussian()
    new = lk.replace(learned, sigma=torch.tensor(0.5))

    assert new.learned
    with pytest.raises(ValueError, match="positive"):
        lk.replace(learned, sigma=torch.tensor(-1.0))


def test_replace_refuses_an_unknown_field():
    with pytest.raises(TypeError):
        lk.replace(Pair(torch.tensor(1.0)), b=1)


@pytest.mark.parametrize("obj", [object(), 3, Pair], ids=["object", "int", "class"])
def test_replace_refuses_what_has_no_fields(obj):
    with pytest.raises(TypeError, match=type(obj).__name__):
        lk.replace(obj, a=1)


def test_replace_is_differentiable():
    post = Pair(torch.tensor(1.0))
    g = grad(lambda a: lk.replace(post, a=a).a ** 2)(torch.tensor(3.0))

    assert g.item() == 6.0


def test_no_tracked_file_calls_copy_replace():
    """`copy.replace` needs Python 3.13, so the code and the docs call `lk.replace`."""

    files = subprocess.run(
        ["git", "ls-files", "*.py", "*.qmd", "*.md"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    needle = "copy." + "replace("
    found = [
        f
        for f in files
        if not f.startswith("docs/_freeze/") and needle in (ROOT / f).read_text(encoding="utf-8")
    ]

    assert found == []
