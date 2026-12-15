"""Tests for the serial package installation contract."""

import importlib
import importlib.abc
import sys

import pytest


class _BlockModule(importlib.abc.MetaPathFinder):
    def __init__(self, blocked):
        self._blocked = blocked

    def find_spec(self, fullname, _path=None, _target=None):
        """Report one module as unavailable while allowing all other imports."""
        if fullname == self._blocked:
            raise ModuleNotFoundError(
                f"No module named '{self._blocked}'", name=self._blocked
            )


def test_serial_imports_do_not_require_mpi4py():
    """Serial package imports remain available without mpi4py."""
    bingo = importlib.import_module("bingo")
    log = importlib.import_module("bingo.util.log")

    assert bingo is not None
    assert not log.USING_MPI


@pytest.mark.parametrize("blocked", ["mpi4py", "dill"])
def test_parallel_archipelago_missing_mpi_extra_is_actionable(monkeypatch, blocked):
    """The parallel module directs users to the MPI optional dependency."""
    monkeypatch.setattr(sys, "meta_path", [_BlockModule(blocked), *sys.meta_path])
    for module_name in tuple(sys.modules):
        if module_name == blocked or module_name.startswith(f"{blocked}."):
            monkeypatch.delitem(sys.modules, module_name)
    monkeypatch.delitem(
        sys.modules,
        "bingo.evolutionary_optimizers.parallel_archipelago",
        raising=False,
    )

    with pytest.raises(ImportError, match=r"bingo-nasa\[MPI\]") as error:
        importlib.import_module("bingo.evolutionary_optimizers.parallel_archipelago")

    assert isinstance(error.value.__cause__, ModuleNotFoundError)
