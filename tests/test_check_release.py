"""Tests of .github/scripts/check_release.py, the release workflow's gate."""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / ".github" / "scripts" / "check_release.py"


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("check_release", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["check_release"] = module
    spec.loader.exec_module(module)
    return module


cr = _load()

CHANGELOG = """\
# What's new

## Unreleased

## v2612.1.0 (unreleased)

### Bug fixes

- Fix something.

## v2612.0.0 (2026-12-08)

First release.

## v2611.0.0 (2026-11-01)

### Notes
"""


@pytest.fixture
def repo(tmp_path: Path) -> tuple[Path, Path]:
    init = tmp_path / "__init__.py"
    changelog = tmp_path / "whats-new.md"
    changelog.write_text(CHANGELOG)
    return init, changelog


def _version(init: Path, version: str) -> None:
    init.write_text(f'"""Package."""\n\n__version__ = "{version}"\n')


class TestParseTag:
    def test_release(self) -> None:
        release = cr.parse_tag("v2612.0.0")
        assert (release.version, release.release, release.rc, release.prerelease) == (
            "2612.0.0",
            "2612.0.0",
            None,
            False,
        )

    def test_release_candidate(self) -> None:
        release = cr.parse_tag("v2612.0.0rc2")
        assert (release.version, release.release, release.rc, release.prerelease) == (
            "2612.0.0rc2",
            "2612.0.0",
            2,
            True,
        )

    @pytest.mark.parametrize(
        "tag",
        [
            "2612.0.0",
            "v2612.0",
            "v2612.0.0a1",
            "v2612.0.0b1",
            "v2612.0.0rc0",
            "v2612.0.0.post1",
            "v2612.0.0.dev1",
            "v2612.0.0-rc1",
            "v2612.0.0rc",
        ],
    )
    def test_refuses_other_tags(self, tag: str) -> None:
        with pytest.raises(cr.ReleaseError, match="neither vX.Y.Z nor vX.Y.ZrcN"):
            cr.parse_tag(tag)


class TestCheck:
    def test_dated_release_passes(self, repo: tuple[Path, Path]) -> None:
        init, changelog = repo
        _version(init, "2612.0.0")
        cr.check(cr.parse_tag("v2612.0.0"), init, changelog)

    def test_release_candidate_of_unreleased_section_passes(self, repo: tuple[Path, Path]) -> None:
        init, changelog = repo
        _version(init, "2612.1.0rc1")
        cr.check(cr.parse_tag("v2612.1.0rc1"), init, changelog)

    def test_release_candidate_of_dated_section_passes(self, repo: tuple[Path, Path]) -> None:
        init, changelog = repo
        _version(init, "2612.0.0rc3")
        cr.check(cr.parse_tag("v2612.0.0rc3"), init, changelog)

    def test_version_must_match_the_tag(self, repo: tuple[Path, Path]) -> None:
        init, changelog = repo
        _version(init, "2604.0.0")
        with pytest.raises(cr.ReleaseError, match=r"does not match grid_doctor.__version__ = '2604.0.0'"):
            cr.check(cr.parse_tag("v2612.0.0"), init, changelog)

    def test_release_candidate_version_must_carry_the_rc(self, repo: tuple[Path, Path]) -> None:
        init, changelog = repo
        _version(init, "2612.1.0")
        with pytest.raises(cr.ReleaseError, match="set __version__ = '2612.1.0rc1'"):
            cr.check(cr.parse_tag("v2612.1.0rc1"), init, changelog)

    def test_release_needs_a_date(self, repo: tuple[Path, Path]) -> None:
        init, changelog = repo
        _version(init, "2612.1.0")
        with pytest.raises(cr.ReleaseError, match="dated 'unreleased'; a release needs its date"):
            cr.check(cr.parse_tag("v2612.1.0"), init, changelog)

    def test_release_candidate_needs_a_date_or_unreleased(self, repo: tuple[Path, Path]) -> None:
        init, changelog = repo
        changelog.write_text(CHANGELOG.replace("v2612.1.0 (unreleased)", "v2612.1.0 (soon)"))
        _version(init, "2612.1.0rc1")
        with pytest.raises(cr.ReleaseError, match="YYYY-MM-DD or 'unreleased'"):
            cr.check(cr.parse_tag("v2612.1.0rc1"), init, changelog)

    def test_missing_section(self, repo: tuple[Path, Path]) -> None:
        init, changelog = repo
        _version(init, "2701.0.0")
        with pytest.raises(cr.ReleaseError, match=r"no section '## v2701.0.0 \(YYYY-MM-DD\)'"):
            cr.check(cr.parse_tag("v2701.0.0"), init, changelog)

    def test_empty_section(self, repo: tuple[Path, Path]) -> None:
        init, changelog = repo
        _version(init, "2611.0.0")
        with pytest.raises(cr.ReleaseError, match="section of v2611.0.0 is empty"):
            cr.check(cr.parse_tag("v2611.0.0"), init, changelog)

    def test_duplicate_section(self, repo: tuple[Path, Path]) -> None:
        init, changelog = repo
        changelog.write_text(CHANGELOG + "\n## v2612.0.0 (2026-12-09)\n\n- Again.\n")
        _version(init, "2612.0.0")
        with pytest.raises(cr.ReleaseError, match="two sections for v2612.0.0"):
            cr.check(cr.parse_tag("v2612.0.0"), init, changelog)

    def test_missing_version_line(self, repo: tuple[Path, Path]) -> None:
        init, changelog = repo
        init.write_text("from ._version import __version__\n")
        with pytest.raises(cr.ReleaseError, match="no __version__"):
            cr.check(cr.parse_tag("v2612.0.0"), init, changelog)


class TestNotes:
    def test_release_notes_are_the_section(self, repo: tuple[Path, Path]) -> None:
        _, changelog = repo
        assert cr.notes(cr.parse_tag("v2612.0.0"), changelog) == (
            "First release.\n\nDocumentation: https://grid-doctor.org/2612.0/whats-new/\n"
        )

    def test_release_candidate_notes_say_so(self, repo: tuple[Path, Path]) -> None:
        _, changelog = repo
        text = cr.notes(cr.parse_tag("v2612.1.0rc2"), changelog)
        assert text.startswith("Release candidate 2 of v2612.1.0.\n\n### Bug fixes")
        assert text.endswith("Documentation: https://grid-doctor.org/latest/whats-new/\n")

    def test_docs_links_work_on_github(self) -> None:
        markdown = (
            "- [`regrid_to_healpix`][grid_doctor.regrid_to_healpix] uses a [weights store](api/weights.md);\n"
            "  see [Working with xarray](accessor.md), [recipes](recipes/index.md),\n"
            "  [a section](api/io.md#saving), [reflow](https://reflow-hpc.org) and [below](#notes)."
            " [Home](index.md)"
        )
        assert cr.for_github(markdown, "https://grid-doctor.org/2612.0") == (
            "- `regrid_to_healpix` uses a [weights store](https://grid-doctor.org/2612.0/api/weights/);\n"
            "  see [Working with xarray](https://grid-doctor.org/2612.0/accessor/), "
            "[recipes](https://grid-doctor.org/2612.0/recipes/),\n"
            "  [a section](https://grid-doctor.org/2612.0/api/io/#saving), [reflow](https://reflow-hpc.org) "
            "and [below](#notes). [Home](https://grid-doctor.org/2612.0/)"
        )


class TestCommandLine:
    def test_check_writes_github_output(
        self,
        repo: tuple[Path, Path],
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        init, changelog = repo
        _version(init, "2612.1.0rc1")
        monkeypatch.setattr(cr, "INIT", init)
        monkeypatch.setattr(cr, "CHANGELOG", changelog)
        output = tmp_path / "github_output"
        monkeypatch.setenv("GITHUB_OUTPUT", str(output))
        assert cr.main(["check", "v2612.1.0rc1"]) == 0
        assert output.read_text() == "version=2612.1.0rc1\nprerelease=true\n"
        assert "release candidate 1 of v2612.1.0" in capsys.readouterr().out

    def test_errors_are_annotations_on_github(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        monkeypatch.setenv("GITHUB_ACTIONS", "true")
        assert cr.main(["check", "v1.0"]) == 1
        assert capsys.readouterr().err.startswith("::error::tag 'v1.0' is neither")

    def test_notes_print_the_section(
        self, repo: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        _, changelog = repo
        monkeypatch.setattr(cr, "CHANGELOG", changelog)
        assert cr.main(["notes", "v2612.0.0"]) == 0
        assert capsys.readouterr().out.startswith("First release.\n\nDocumentation: ")

    def test_version_prints_the_package_version(
        self, repo: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        init, _ = repo
        _version(init, "2612.0.0")
        monkeypatch.setattr(cr, "INIT", init)
        assert cr.main(["version"]) == 0
        assert capsys.readouterr().out == "2612.0.0\n"

    def test_check_needs_a_tag(self) -> None:
        with pytest.raises(SystemExit):
            cr.main(["check"])
