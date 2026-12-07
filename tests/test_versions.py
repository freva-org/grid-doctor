"""``grid_doctor.show_versions`` (``grid_doctor._versions``)."""

from __future__ import annotations

import importlib.metadata
import io
from pathlib import Path

import pytest

import grid_doctor as gd
import grid_doctor._versions as _versions
from grid_doctor import config


def _report() -> str:
    stream = io.StringIO()
    gd.show_versions(file=stream)
    return stream.getvalue()


class TestShowVersions:
    def test_sections_and_package_version(self) -> None:
        text = _report()
        for title in ("--- grid-doctor", "--- dependencies", "--- ESMF", "--- configuration"):
            assert title in text
        assert f"grid-doctor           {gd.__version__}" in text
        assert f"xarray                {importlib.metadata.version('xarray')}" in text

    def test_prints_to_stdout_by_default(self, capsys: pytest.CaptureFixture[str]) -> None:
        gd.show_versions()
        assert "--- dependencies" in capsys.readouterr().out

    def test_missing_packages_are_reported_not_raised(self, monkeypatch: pytest.MonkeyPatch) -> None:
        real = importlib.metadata.version

        def version(name: str) -> str:
            if name in ("esmpy", "zarr"):
                raise importlib.metadata.PackageNotFoundError(name)
            return real(name)

        monkeypatch.setattr(_versions.importlib.metadata, "version", version)
        info = _versions.versions_info()
        assert info["dependencies"]["zarr"] == "not installed"
        assert info["ESMF"]["esmpy"] == "not installed"

    def test_executables(self, monkeypatch: pytest.MonkeyPatch) -> None:
        found = {"ESMF_RegridWeightGen": "/opt/esmf/bin/ESMF_RegridWeightGen"}
        monkeypatch.setattr(_versions.shutil, "which", found.get)
        monkeypatch.delenv("SLURM_JOB_ID", raising=False)
        esmf = _versions.versions_info()["ESMF"]
        assert esmf["ESMF_RegridWeightGen"] == "/opt/esmf/bin/ESMF_RegridWeightGen"
        assert esmf["mpirun"] == "not found"

    def test_srun_inside_slurm_jobs(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("SLURM_JOB_ID", "42")
        assert "srun" in _versions.versions_info()["ESMF"]

    def test_configured_weightgen(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(_versions.shutil, "which", lambda name: f"/sw/{name}")
        with config.set(esmf_regrid_weightgen="/sw/esmf/ESMF_RegridWeightGen_mpi"):
            esmf = _versions.versions_info()["ESMF"]
        assert esmf["/sw/esmf/ESMF_RegridWeightGen_mpi"] == "/sw//sw/esmf/ESMF_RegridWeightGen_mpi"

    def test_config_files(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(config, "loaded_files", ())
        assert _versions.versions_info()["configuration"]["config files"] == "none"
        files = (tmp_path / "a.toml", tmp_path / "b.toml")
        monkeypatch.setattr(config, "loaded_files", files)
        assert _versions.versions_info()["configuration"]["config files"] == f"{files[0]}, {files[1]}"


class TestEsmfComm:
    @pytest.mark.parametrize(
        ("content", "expected"), [("ESMF_COMM=openmpi\n", "openmpi"), ("ESMF_COMM = mpiuni\n", "mpiuni")]
    )
    def test_reads_esmf_mk(self, tmp_path: Path, content: str, expected: str) -> None:
        mk = tmp_path / "esmf.mk"
        mk.write_text(f"ESMF_VERSION_STRING=8.8.0\n{content}ESMF_OS=Linux\n")
        assert _versions._esmf_comm({"ESMFMKFILE": str(mk)}) == expected

    def test_esmf_mk_without_comm(self, tmp_path: Path) -> None:
        mk = tmp_path / "esmf.mk"
        mk.write_text("ESMF_VERSION_STRING=8.8.0\n")
        assert _versions._esmf_comm({"ESMFMKFILE": str(mk)}) == "unknown"

    def test_falls_back_to_the_prefix(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        (tmp_path / "lib").mkdir()
        (tmp_path / "lib" / "esmf.mk").write_text("ESMF_COMM=mpich\n")
        monkeypatch.setattr(_versions.sys, "prefix", str(tmp_path))
        assert _versions._esmf_comm({}) == "mpich"

    def test_without_esmf(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(_versions.sys, "prefix", str(tmp_path))
        assert _versions._esmf_comm({"ESMFMKFILE": str(tmp_path / "missing.mk")}) == "unknown (no esmf.mk found)"
