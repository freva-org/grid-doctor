"""Unit tests for the optional-dependency helpers.

``test_optional_deps.py`` checks the same behaviour end to end in
subprocesses; these run in-process so coverage sees them.
"""

from __future__ import annotations

import logging
import sys
import types

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from grid_doctor import _optional, cli
from grid_doctor._optional import is_available, require
from grid_doctor.remap import _sparse


def fake_module(monkeypatch: pytest.MonkeyPatch, name: str, version: str | None) -> types.ModuleType:
    """Put a stand-in module with *version* into ``sys.modules``."""
    module = types.ModuleType(name)
    if version is not None:
        module.__version__ = version  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, name, module)
    return module


class TestRequire:
    def test_returns_the_module(self) -> None:
        assert require("numpy", extra="x", feature="Test") is np

    def test_missing_module_names_the_extra(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setitem(sys.modules, "gd_absent", None)
        with pytest.raises(ModuleNotFoundError, match=r"Test needs .*gd_absent.*grid-doctor\[demo\]"):
            require("gd_absent", extra="demo", feature="Test")

    def test_broken_install_is_passed_on(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """An import error from inside the module is not blamed on the extra."""

        def broken(name: str) -> types.ModuleType:
            raise ModuleNotFoundError("No module named 'inner'", name="inner")

        monkeypatch.setattr(_optional.importlib, "import_module", broken)
        with pytest.raises(ModuleNotFoundError, match="inner") as info:
            require("outer", extra="demo", feature="Test")
        assert "grid-doctor[" not in str(info.value)

    @pytest.mark.parametrize("version", ["3", "3.0.0", "3.1.5", "3.1.5rc1", "10.0"])
    def test_new_enough(self, monkeypatch: pytest.MonkeyPatch, version: str) -> None:
        module = fake_module(monkeypatch, "gd_fake", version)
        assert require("gd_fake", extra="demo", feature="Test", min_version="3") is module

    @pytest.mark.parametrize("version", ["2.18.7", "2.99", "0.1", "unknown"])
    def test_too_old(self, monkeypatch: pytest.MonkeyPatch, version: str) -> None:
        fake_module(monkeypatch, "gd_fake", version)
        with pytest.raises(ImportError, match=rf"gd_fake>=3, but gd_fake {version} is installed") as info:
            require("gd_fake", extra="demo", feature="Test", min_version="3")
        assert not isinstance(info.value, ModuleNotFoundError)
        assert "grid-doctor[demo]" in str(info.value)

    def test_version_from_metadata(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Without ``__version__`` the installed distribution is asked."""
        fake_module(monkeypatch, "pytest", None)
        require("pytest", extra="demo", feature="Test", min_version="1")

    def test_unknown_version_counts_as_too_old(self, monkeypatch: pytest.MonkeyPatch) -> None:
        fake_module(monkeypatch, "gd_no_dist", None)
        with pytest.raises(ImportError, match="gd_no_dist 0 is installed"):
            require("gd_no_dist", extra="demo", feature="Test", min_version="1")


class TestIsAvailable:
    def test_installed(self) -> None:
        assert is_available("numpy")

    def test_missing(self) -> None:
        assert not is_available("gd_surely_not_installed")

    def test_finder_errors_mean_missing(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def broken(name: str) -> None:
            raise ValueError(name)

        is_available.cache_clear()
        monkeypatch.setattr(_optional.importlib.util, "find_spec", broken)
        try:
            assert not is_available("numpy")
        finally:
            is_available.cache_clear()


class TestCliLazyHelpers:
    def test_loads_on_first_use(self) -> None:
        from grid_doctor.cli.script_utils import download_file

        assert cli.download_file is download_file

    def test_unknown_name(self) -> None:
        with pytest.raises(AttributeError, match="no attribute 'nope'"):
            cli.nope  # noqa: B018


class TestScipyFallback:
    @pytest.fixture
    def no_numba(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(_sparse, "_numba_available", lambda: False)
        monkeypatch.setattr(_sparse, "_NUMBA_KERNELS", False)
        monkeypatch.setattr(_sparse, "_warned_no_numba", False)
        monkeypatch.setitem(sys.modules, "numba", None)

    def test_warns_once_about_memory(self, no_numba: None, caplog: pytest.LogCaptureFixture) -> None:
        matrix = csr_matrix(np.array([[0.5, 0.5, 0.0], [0.0, 0.0, 1.0]]))
        with caplog.at_level(logging.WARNING, logger=_sparse.logger.name):
            first = _sparse.apply_weights_nd(np.array([1.0, 3.0, 5.0]), matrix=matrix)
            _sparse.apply_weights_nd(np.array([1.0, 3.0, 5.0]), matrix=matrix)
        np.testing.assert_allclose(first, [2.0, 5.0])
        warnings = [r for r in caplog.records if "grid-doctor[fast]" in r.getMessage()]
        assert len(warnings) == 1
        assert "memory" in warnings[0].getMessage()

    def test_explicit_numba_backend_names_the_extra(self, no_numba: None) -> None:
        with pytest.raises(ModuleNotFoundError, match=r"grid-doctor\[fast\]"):
            _sparse.apply_weights_nd(np.ones(2), matrix=csr_matrix(np.eye(2)), backend="numba")
