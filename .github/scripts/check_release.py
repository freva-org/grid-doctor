"""Check that a release tag, the package version and the changelog agree.

Used by ``.github/workflows/release.yaml`` before anything is built or
uploaded, and by ``tox -e release`` to create the tag::

    python .github/scripts/check_release.py check v2612.0.0
    python .github/scripts/check_release.py notes v2612.0.0rc1
    python .github/scripts/check_release.py version
    python .github/scripts/check_release.py tag [--dry-run] [--yes]

Rules:

* Tags are ``vX.Y.Z`` (a release) or ``vX.Y.ZrcN`` (a release candidate).
  Anything else, e.g. ``a1``, ``b1``, ``.post1`` or ``.dev1``, is refused.
* ``grid_doctor.__version__`` is the tag without its ``v``.
* ``docs/whats-new.md`` has a section ``## vX.Y.Z (<date>)`` for the
  version, with at least one entry.  A release needs a real date
  (``YYYY-MM-DD``); a release candidate shares the section of its coming
  release, which may still say ``(unreleased)``.

``check`` writes ``version`` and ``prerelease`` to ``$GITHUB_OUTPUT``
when that variable is set.  ``notes`` prints the section, which becomes
the text of the GitHub release.  ``version`` prints ``__version__``.

``tag`` releases what is on ``main``: it clones the branch from the
``origin`` remote of this checkout (so local changes do not matter),
checks the version and changelog there, refuses versions that are not
newer than every existing release tag, asks, and pushes an annotated tag
``v<__version__>``.  The tag is made with the ``user.name`` and
``user.email`` (and signing setup) of this checkout, so they need not be
set globally.  The push starts the release workflow.

Only the standard library is used, so the script runs before any
dependency is installed.
"""

from __future__ import annotations

import argparse
import datetime
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
INIT = ROOT / "src" / "grid_doctor" / "__init__.py"
CHANGELOG = ROOT / "docs" / "whats-new.md"

TAG = re.compile(r"v(?P<release>\d+\.\d+\.\d+)(?:rc(?P<rc>[1-9]\d*))?")
VERSION = re.compile(r"""^__version__\s*=\s*["']([^"']+)["']""", re.MULTILINE)
HEADING = re.compile(r"^## v(?P<release>\d+\.\d+\.\d+) \((?P<date>[^)]*)\)\s*$")
CROSS_REFERENCE = re.compile(r"\[(?P<text>[^\]]+)\]\[[\w.]+\]")
RELATIVE_LINK = re.compile(r"\]\((?!https?://|#)(?P<page>[\w/.-]*?)(?:index)?\.md(?P<anchor>#[\w-]+)?\)")
SITE = "https://grid-doctor.org"


class ReleaseError(Exception):
    """The tag, the version and the changelog do not agree."""


@dataclass(frozen=True)
class Release:
    """What a tag asks to publish."""

    tag: str
    version: str
    release: str
    rc: int | None

    @property
    def prerelease(self) -> bool:
        """``True`` for release candidates."""
        return self.rc is not None

    @property
    def order(self) -> tuple[tuple[int, ...], float]:
        """Sort key: ``2612.0.0rc1 < 2612.0.0rc2 < 2612.0.0 < 2612.0.1``."""
        return tuple(int(part) for part in self.release.split(".")), math.inf if self.rc is None else self.rc


def parse_tag(tag: str) -> Release:
    """Return the release a tag names, or raise `ReleaseError`."""
    match = TAG.fullmatch(tag)
    if match is None:
        raise ReleaseError(
            f"tag {tag!r} is neither vX.Y.Z nor vX.Y.ZrcN; other pre-releases (a, b, .post, .dev) are not published"
        )
    rc = match.group("rc")
    version = tag.removeprefix("v")
    return Release(tag, version, match.group("release"), int(rc) if rc else None)


def package_version(init: Path | None = None) -> str:
    """Return ``__version__`` as written in *init*, without importing it."""
    init = init or INIT
    match = VERSION.search(init.read_text(encoding="utf-8"))
    if match is None:
        raise ReleaseError(f"no __version__ = '...' line in {init}")
    return match.group(1)


def changelog_section(release: Release, changelog: Path | None = None) -> tuple[str, str]:
    """Return the date and the body of the changelog section of *release*."""
    changelog = changelog or CHANGELOG
    lines = changelog.read_text(encoding="utf-8").splitlines()
    start = None
    date = ""
    for index, line in enumerate(lines):
        match = HEADING.match(line)
        if match and match.group("release") == release.release:
            if start is not None:
                raise ReleaseError(f"{changelog.name} has two sections for v{release.release}")
            start, date = index, match.group("date").strip()
    if start is None:
        raise ReleaseError(
            f"{changelog.name} has no section '## v{release.release} (YYYY-MM-DD)'; "
            "add one with the changes of this release"
        )
    end = next((i for i in range(start + 1, len(lines)) if lines[i].startswith("## ")), len(lines))
    body = "\n".join(lines[start + 1 : end]).strip()
    return date, body


def check(release: Release, init: Path | None = None, changelog: Path | None = None) -> None:
    """Raise `ReleaseError` unless *release* may be published."""
    changelog = changelog or CHANGELOG
    version = package_version(init)
    if version != release.version:
        raise ReleaseError(
            f"tag {release.tag} does not match grid_doctor.__version__ = {version!r}; "
            f"set __version__ = {release.version!r} or tag v{version}"
        )
    date, body = changelog_section(release, changelog)
    if not (release.prerelease and date.lower() == "unreleased"):
        try:
            datetime.date.fromisoformat(date)
        except ValueError:
            wanted = "YYYY-MM-DD or 'unreleased'" if release.prerelease else "its date as YYYY-MM-DD"
            raise ReleaseError(
                f"the {changelog.name} section of v{release.release} is dated {date!r}; "
                f"a {'release candidate' if release.prerelease else 'release'} needs {wanted}"
            ) from None
    entries = [line for line in body.splitlines() if line.strip() and not line.startswith("#")]
    if not entries:
        raise ReleaseError(f"the {changelog.name} section of v{release.release} is empty")


def for_github(markdown: str, docs: str) -> str:
    """Rewrite docs-only Markdown for a GitHub release page.

    Cross-references such as ``[`f`][grid_doctor.f]`` become their text,
    and links to other docs pages (``api/weights.md``) point to *docs*.
    """
    markdown = CROSS_REFERENCE.sub(r"\g<text>", markdown)

    def absolute(match: re.Match[str]) -> str:
        page = match.group("page").rstrip("/")
        return f"]({docs}/{page + '/' if page else ''}{match.group('anchor') or ''})"

    return RELATIVE_LINK.sub(absolute, markdown)


def notes(release: Release, changelog: Path | None = None) -> str:
    """Return the release notes of *release*: its changelog section, for GitHub."""
    _, body = changelog_section(release, changelog)
    # Releases get their own docs version X.Y (docs.yaml); release candidates do not.
    docs = f"{SITE}/latest" if release.prerelease else f"{SITE}/{release.release.rsplit('.', 1)[0]}"
    text = for_github(body, docs) + f"\n\nDocumentation: {docs}/whats-new/\n"
    if release.prerelease:
        return f"Release candidate {release.rc} of v{release.release}.\n\n{text}"
    return text


def _git(*args: str, cwd: Path) -> str:
    """Run git in *cwd* and return its output, or raise `ReleaseError`."""
    git = shutil.which("git")
    if git is None:
        raise ReleaseError("git is not installed")
    result = subprocess.run([git, *args], cwd=cwd, capture_output=True, text=True, check=False)
    if result.returncode:
        raise ReleaseError(f"git {' '.join(args)} failed: {result.stderr.strip() or result.stdout.strip()}")
    return result.stdout.strip()


#: Settings of the checkout that the tag needs: who tags, and how tags are
#: signed.  The tag is made in a fresh clone, which would only see the
#: global git config.
IDENTITY = ("user.name", "user.email")
SIGNING = ("user.signingkey", "tag.gpgSign", "gpg.format", "gpg.program", "gpg.ssh.program")


def tagger_options(cwd: Path) -> list[str]:
    """Return ``-c key=value`` options with the tagger identity and signing setup of *cwd*.

    Values are resolved like git does in *cwd*: repository config first,
    then the global and the system config.
    """
    options: list[str] = []
    for key in (*IDENTITY, *SIGNING):
        try:
            value = _git("config", "--get", key, cwd=cwd)
        except ReleaseError:
            value = ""
        if not value and key in IDENTITY:
            raise ReleaseError(
                f"git does not know who you are ({key} is not set); set it for this repository with "
                f'`git config {key} "..."` in {cwd}'
            )
        if value:
            options += ["-c", f"{key}={value}"]
    return options


def newer_than_tags(release: Release, tags: list[str]) -> None:
    """Raise `ReleaseError` unless *release* is newer than every release tag in *tags*.

    Tags that are not ``vX.Y.Z`` or ``vX.Y.ZrcN`` are ignored.
    """
    if release.tag in tags:
        raise ReleaseError(f"tag {release.tag} exists already; bump __version__ first")
    releases = []
    for tag in tags:
        try:
            releases.append(parse_tag(tag))
        except ReleaseError:
            continue
    if not releases:
        return
    latest = max(releases, key=lambda other: other.order)
    if release.order <= latest.order:
        raise ReleaseError(f"{release.version} is not newer than the latest tag {latest.tag}; bump __version__ first")


def tag(
    *,
    branch: str = "main",
    remote: str = "origin",
    dry_run: bool = False,
    yes: bool = False,
    ask: Callable[[str], str] = input,
) -> Release | None:
    """Tag *branch* of *remote* with its ``__version__`` and push the tag.

    Returns the release, or ``None`` for a dry run or a declined prompt.
    """
    url = _git("remote", "get-url", remote, cwd=ROOT)
    tagger = tagger_options(ROOT)
    with tempfile.TemporaryDirectory(prefix="grid-doctor-release-") as tmp:
        clone = Path(tmp) / "repo"
        _git("clone", "--quiet", "--branch", branch, "--filter=blob:none", url, str(clone), cwd=Path(tmp))
        init = clone / INIT.relative_to(ROOT)
        changelog = clone / CHANGELOG.relative_to(ROOT)
        release = parse_tag(f"v{package_version(init)}")
        check(release, init, changelog)
        newer_than_tags(release, _git("tag", "--list", "v*", cwd=clone).split())
        commit = _git("log", "-1", "--format=%h %s", cwd=clone)
        kind = f"release candidate {release.rc} of v{release.release}" if release.prerelease else "release"
        print(f"{release.tag} ({kind}) on {branch} of {url}: {commit}")
        if dry_run:
            print("Dry run: nothing was tagged.")
            return None
        if not yes and ask(f"Create and push tag {release.tag}? [y/N] ").strip().lower() not in ("y", "yes"):
            print("Nothing was tagged.")
            return None
        _git(*tagger, "tag", "--annotate", release.tag, "--message", f"grid-doctor {release.version}", cwd=clone)
        _git("push", "--quiet", "origin", f"refs/tags/{release.tag}", cwd=clone)
    print(f"Pushed {release.tag}; the release workflow publishes it.")
    return release


def main(argv: list[str] | None = None) -> int:
    """Run the command line interface."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    for name, text in (("check", "check a tag before publishing"), ("notes", "print the release notes of a tag")):
        command = commands.add_parser(name, help=text)
        command.add_argument("tag", help="release tag, e.g. v2612.0.0 or v2612.0.0rc1")
    commands.add_parser("version", help="print __version__")
    tagging = commands.add_parser("tag", help="tag the version on main and push the tag")
    tagging.add_argument("--branch", default="main", help="branch to release (default: main)")
    tagging.add_argument("--remote", default="origin", help="remote to clone and push to (default: origin)")
    tagging.add_argument("--dry-run", action="store_true", help="check only, do not tag")
    tagging.add_argument("-y", "--yes", action="store_true", help="do not ask before pushing the tag")
    args = parser.parse_args(argv)
    try:
        if args.command == "version":
            print(package_version())
            return 0
        if args.command == "tag":
            tag(branch=args.branch, remote=args.remote, dry_run=args.dry_run, yes=args.yes)
            return 0
        release = parse_tag(args.tag)
        if args.command == "notes":
            sys.stdout.write(notes(release))
            return 0
        check(release)
    except ReleaseError as error:
        print(f"::error::{error}" if os.environ.get("GITHUB_ACTIONS") else f"error: {error}", file=sys.stderr)
        return 1
    kind = f"release candidate {release.rc} of v{release.release}" if release.prerelease else "release"
    print(f"{release.tag}: version, tag and changelog agree ({kind})")
    output = os.environ.get("GITHUB_OUTPUT")
    if output:
        with open(output, "a", encoding="utf-8") as stream:
            stream.write(f"version={release.version}\nprerelease={str(release.prerelease).lower()}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
