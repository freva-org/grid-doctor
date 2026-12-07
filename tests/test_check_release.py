"""Tests of .github/scripts/check_release.py, the release workflow's gate."""

import importlib.util
import subprocess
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


def _run(*args: str, cwd: Path) -> str:
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


class TestTag:
    """``tag`` against a local bare repository standing in for GitHub."""

    @pytest.fixture
    def remote(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
        # Like a machine without a global git identity: the checkout's own
        # config is the only place that says who tags.
        global_config = tmp_path / "gitconfig"
        global_config.write_text("")
        monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(global_config))
        monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
        for who in ("AUTHOR", "COMMITTER"):
            for what in ("NAME", "EMAIL"):
                monkeypatch.delenv(f"GIT_{who}_{what}", raising=False)
        monkeypatch.setenv("EMAIL", "")  # git falls back to it for the email
        origin = tmp_path / "origin.git"
        work = tmp_path / "work"
        _run("init", "--quiet", "--bare", "--initial-branch=main", str(origin), cwd=tmp_path)
        _run("clone", "--quiet", str(origin), str(work), cwd=tmp_path)
        _run("config", "user.name", "Local Tagger", cwd=work)
        _run("config", "user.email", "tagger@example.org", cwd=work)
        (work / "src" / "grid_doctor").mkdir(parents=True)
        (work / "docs").mkdir()
        (work / "docs" / "whats-new.md").write_text(CHANGELOG)
        self._commit(work, "2612.0.0")
        monkeypatch.setattr(cr, "ROOT", work)
        monkeypatch.setattr(cr, "INIT", work / "src" / "grid_doctor" / "__init__.py")
        monkeypatch.setattr(cr, "CHANGELOG", work / "docs" / "whats-new.md")
        return origin, work

    @staticmethod
    def _commit(work: Path, version: str, push: bool = True) -> None:
        _version(work / "src" / "grid_doctor" / "__init__.py", version)
        _run("add", "--all", cwd=work)
        _run("commit", "--quiet", "--message", f"version {version}", cwd=work)
        if push:
            _run("push", "--quiet", "origin", "HEAD:main", cwd=work)

    @staticmethod
    def _tags(origin: Path) -> list[str]:
        return _run("tag", "--list", cwd=origin).split()

    def test_tags_main_and_pushes_the_tag(self, remote: tuple[Path, Path], capsys: pytest.CaptureFixture[str]) -> None:
        origin, _ = remote
        release = cr.tag(yes=True)
        assert release is not None and release.tag == "v2612.0.0"
        assert self._tags(origin) == ["v2612.0.0"]
        assert _run("cat-file", "-t", "v2612.0.0", cwd=origin) == "tag"  # annotated
        assert _run("rev-parse", "v2612.0.0^{commit}", cwd=origin) == _run("rev-parse", "main", cwd=origin)
        assert "Pushed v2612.0.0" in capsys.readouterr().out

    def test_tags_with_the_identity_of_the_checkout(self, remote: tuple[Path, Path]) -> None:
        origin, _ = remote
        cr.tag(yes=True)
        tagger = _run("for-each-ref", "--format=%(taggername) %(taggeremail)", "refs/tags/v2612.0.0", cwd=origin)
        assert tagger == "Local Tagger <tagger@example.org>"

    def test_without_identity_nothing_is_cloned_or_asked(self, remote: tuple[Path, Path]) -> None:
        origin, work = remote
        _run("config", "--unset", "user.email", cwd=work)
        asked: list[str] = []
        with pytest.raises(cr.ReleaseError, match=r"user.email is not set.*git config user.email"):
            cr.tag(ask=lambda question: asked.append(question) or "y")
        assert asked == []
        assert self._tags(origin) == []

    def test_signing_setup_is_passed_on(self, remote: tuple[Path, Path]) -> None:
        _, work = remote
        _run("config", "gpg.format", "ssh", cwd=work)
        _run("config", "user.signingkey", "~/.ssh/id_ed25519.pub", cwd=work)
        assert cr.tagger_options(work) == [
            "-c",
            "user.name=Local Tagger",
            "-c",
            "user.email=tagger@example.org",
            "-c",
            "user.signingkey=~/.ssh/id_ed25519.pub",
            "-c",
            "gpg.format=ssh",
        ]

    def test_uses_main_not_the_local_checkout(self, remote: tuple[Path, Path]) -> None:
        origin, work = remote
        self._commit(work, "2701.0.0", push=False)  # local only
        release = cr.tag(yes=True)
        assert release is not None and release.version == "2612.0.0"
        assert self._tags(origin) == ["v2612.0.0"]

    def test_asks_before_pushing(self, remote: tuple[Path, Path]) -> None:
        origin, _ = remote
        questions: list[str] = []
        assert cr.tag(ask=lambda question: questions.append(question) or "n") is None
        assert questions == ["Create and push tag v2612.0.0? [y/N] "]
        assert self._tags(origin) == []
        assert cr.tag(ask=lambda question: "y") is not None
        assert self._tags(origin) == ["v2612.0.0"]

    def test_dry_run_tags_nothing(self, remote: tuple[Path, Path], capsys: pytest.CaptureFixture[str]) -> None:
        origin, _ = remote
        assert cr.tag(dry_run=True) is None
        assert self._tags(origin) == []
        assert "v2612.0.0 (release) on main of" in capsys.readouterr().out

    def test_refuses_an_existing_tag(self, remote: tuple[Path, Path]) -> None:
        cr.tag(yes=True)
        with pytest.raises(cr.ReleaseError, match="tag v2612.0.0 exists already"):
            cr.tag(yes=True)

    def test_refuses_an_older_version(self, remote: tuple[Path, Path]) -> None:
        origin, work = remote
        cr.tag(yes=True)
        changelog = CHANGELOG.replace(
            "## v2611.0.0 (2026-11-01)\n\n### Notes\n", "## v2611.0.0 (2026-11-01)\n\n- Old.\n"
        )
        (work / "docs" / "whats-new.md").write_text(changelog)
        self._commit(work, "2611.0.0")
        with pytest.raises(cr.ReleaseError, match="2611.0.0 is not newer than the latest tag v2612.0.0"):
            cr.tag(yes=True)

    def test_release_candidates_before_the_release(self, remote: tuple[Path, Path]) -> None:
        origin, work = remote
        self._commit(work, "2612.1.0rc1")
        cr.tag(yes=True)
        self._commit(work, "2612.1.0rc2")
        cr.tag(yes=True)
        changelog = CHANGELOG.replace("v2612.1.0 (unreleased)", "v2612.1.0 (2026-12-20)")
        (work / "docs" / "whats-new.md").write_text(changelog)
        self._commit(work, "2612.1.0")
        cr.tag(yes=True)
        assert self._tags(origin) == ["v2612.1.0", "v2612.1.0rc1", "v2612.1.0rc2"]
        self._commit(work, "2612.1.0rc3")
        with pytest.raises(cr.ReleaseError, match="2612.1.0rc3 is not newer than the latest tag v2612.1.0"):
            cr.tag(yes=True)

    def test_checks_the_changelog_of_main(self, remote: tuple[Path, Path]) -> None:
        _, work = remote
        self._commit(work, "2612.1.0")  # section still says (unreleased)
        with pytest.raises(cr.ReleaseError, match="dated 'unreleased'; a release needs its date"):
            cr.tag(yes=True)

    def test_unknown_branch(self, remote: tuple[Path, Path]) -> None:
        with pytest.raises(cr.ReleaseError, match="git clone .* failed"):
            cr.tag(branch="no-such-branch", yes=True)

    def test_command_line(self, remote: tuple[Path, Path], capsys: pytest.CaptureFixture[str]) -> None:
        origin, _ = remote
        assert cr.main(["tag", "--dry-run"]) == 0
        assert cr.main(["tag", "--yes"]) == 0
        assert self._tags(origin) == ["v2612.0.0"]
        assert cr.main(["tag", "--yes"]) == 1
        assert "tag v2612.0.0 exists already" in capsys.readouterr().err


class TestNewerThanTags:
    def test_ignores_other_tags(self) -> None:
        cr.newer_than_tags(cr.parse_tag("v2612.0.0"), ["nightly", "v1.0", "v2611.0.0"])

    def test_without_tags(self) -> None:
        cr.newer_than_tags(cr.parse_tag("v2612.0.0rc1"), [])

    def test_missing_git(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(cr.shutil, "which", lambda name: None)
        with pytest.raises(cr.ReleaseError, match="git is not installed"):
            cr._git("status", cwd=Path.cwd())
