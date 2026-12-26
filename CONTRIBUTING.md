# Contributing to grid-doctor

Bug reports, ideas and pull requests are welcome. For a bug, open an
[issue](https://github.com/freva-org/grid-doctor/issues/new/choose); the
bug report form asks for a short example, the full error message and the
output of

```console
python -c "import grid_doctor; grid_doctor.show_versions()"
```

which lists the versions of grid-doctor, its dependencies and ESMF.

## Development environment

grid-doctor needs [ESMF](https://earthsystemmodeling.org/regrid/) to
compute remapping weights, and ESMF only comes from conda-forge. Create
a conda environment with ESMF and install grid-doctor into it in editable
mode, with the development tools:

```console
mamba create -n grid-doctor -c conda-forge python=3.13 "esmf=*=mpi_openmpi_*" esmpy
mamba activate grid-doctor
git clone git@github.com:freva-org/grid-doctor.git
cd grid-doctor
python -m pip install -e ".[dev]"   # also installs tox and pre-commit
pre-commit install                   # installs the pre-commit and pre-push hooks
```

All checks run as [tox](https://tox.wiki) environments, the same ones CI
uses, so a check that passes locally passes in CI. They are configured in
`[tool.tox]` in `pyproject.toml`:

| Command | What it does |
|---|---|
| `tox -e format [-- FILES]` | fixes what ruff can fix and formats the code |
| `tox -e lint [-- FILES]` | ruff, ruff format check and codespell |
| `tox -e types` | mypy in strict mode on `src/grid_doctor` |
| `tox -e test` | the test suite with coverage (at least 65 %) |
| `tox -e test-mpi` | the same with YAC and mpi4py installed, so the YAC and `batch-grid-doctor` tests run too (needs MPI) |
| `tox -e docs` | spelling and a strict build of the documentation |
| `tox -e docs-serve` | the documentation on <http://localhost:8000>, rebuilt on every change |
| `tox -e release` | tags a release, see [Releasing](#releasing) |

`lint` and `format` check `src` unless you pass files. `tox -e test` uses
the packages of the conda environment it is started from (that is where
ESMF comes from), so run it with the environment above activated.

### Optional dependencies

zarr, s3fs, numba and requests are extras (see `pyproject.toml`), so
code outside `grid_doctor.io` and `grid_doctor.cli` must not import them
at module level. Import them where they are used, through
`grid_doctor._optional.require`, which names the extra when the package
is missing; type-only imports go under `TYPE_CHECKING`.
`tests/test_optional_deps.py` fails when the base install pulls one in.

## Git hooks

`pre-commit install` installs two hooks, both defined in
`.pre-commit-config.yaml`. They call the tox environments above, so they
check exactly what CI checks.

### pre-commit: quick checks of the staged files

Each `git commit` runs, in this order:

1. **format** (staged files in `src/grid_doctor/`): `tox -e format` on
   those files. If it changes anything, pre-commit reports "files were
   modified by this hook" and the commit stops; the fixes are in your
   working tree, not yet staged. Look at them, `git add` them and commit
   again. If ruff finds a problem it cannot fix itself (a missing
   docstring, say), the hook fails without reformatting; **lint** below
   shows the problem.
2. **lint** (staged files in `src/grid_doctor/`): `tox -e lint` on those
   files: ruff, the formatting check and codespell.
3. **types** (if anything in `src/grid_doctor/` is staged): `tox -e types`
   on the whole package. mypy follows imports anyway, and a change in one
   module can break the modules importing it, so checking only the staged
   files would miss errors. Its cache keeps the run short.
4. **docs-spell** (staged files in `docs/`): codespell on those files.

A commit that touches neither `src/grid_doctor/` nor `docs/` runs none of
them.

### pre-push: the full suite

Each `git push` runs the checks of CI on the whole code:

1. **checks**: `tox -p auto -e lint,types,docs`, in parallel. If one of
   them fails, tox prints its output and the push stops before the tests.
2. **test**: `tox -e test`, the full test suite with coverage.

The tests take a few minutes. A push only goes out when everything
passes.

### Running and skipping hooks

```console
pre-commit run --all-files                 # the commit hooks on every file
pre-commit run --hook-stage pre-push       # the push hooks without pushing
SKIP=test git push                         # push without running the tests
git commit --no-verify                     # commit without any hook
```

Skip hooks only for a reason, e.g. a work-in-progress branch: CI runs
every check on each pull request anyway, and a pull request is only
merged when they pass.

## Pull requests

* Add tests for new behaviour and for fixed bugs; they go under `tests/`,
  in the folder of the module they test.
* Every change users notice (a new feature, a changed default, a fixed
  bug) gets a line in the section of the coming release at the top of
  [`docs/whats-new.md`](docs/whats-new.md). The release notes are made
  from that section.
* Public functions have numpy-style docstrings with an `Examples`
  section; they are rendered in the API reference.
* The pull request template has a short checklist of these points.

## Documentation

The documentation is built with [Zensical](https://zensical.org) from the
`docs/` directory and configured in `mkdocs.yml`.

```console
tox -e docs        # spelling and a strict build into site/
tox -e docs-serve  # serve on http://localhost:8000 with live reload
```

Add a page as a Markdown file under `docs/` and list it in the `nav` of
`mkdocs.yml`. Images and other static files go under `docs/assets/`. API
reference pages render docstrings with
[mkdocstrings](https://mkdocstrings.github.io/): a line such as
`::: grid_doctor.save_pyramid` inserts the documentation of that object.

### Pages shared with the Waterpark docs

`docs/shared/technical-decisions.md` and `docs/shared/high-level-access.md`
are also published in the Waterpark documentation, which vendors
`docs/shared/` at a pinned commit. Here they are included by the short
pages `docs/technical-decisions.md` and `docs/high-level-access.md`. Edit
the files in `docs/shared/`, and keep them self-contained: no mkdocstrings
cross-references, and absolute `https://grid-doctor.org/...` links for
pages that only exist in this site.

### Publishing

The documentation at <https://grid-doctor.org> is versioned with
[Zensical's fork of mike](https://github.com/squidfunk/mike) and served by
GitHub Pages from the `gh-pages` branch (`.github/workflows/docs.yaml`):

* every push to `main` updates the version `dev`,
* a release tag `vX.Y.Z` deploys the version `X.Y` with the alias
  `latest`; the site root redirects there.

To preview the versioned site locally, deploy into your local `gh-pages`
branch without pushing and serve it:

```console
tox -e docs-deploy -- deploy dev
tox -e docs-deploy -- serve
```

## Releasing

Versions are `YYMM.MINOR.PATCH`, e.g. `2612.0.0` for December 2026, and
release candidates add `rcN`, e.g. `2612.0.0rc1`. A release is made from
what is on `main`:

1. Set `__version__` in `src/grid_doctor/__init__.py`.
2. For a release, replace `(unreleased)` in the version's section of
   `docs/whats-new.md` with the date, e.g. `## v2612.0.0 (2026-12-08)`.
   A release candidate may keep `(unreleased)`.
3. Merge both into `main`, then run

   ```console
   tox -e release -- --dry-run   # checks only
   tox -e release                # asks, then tags and pushes
   ```

`tox -e release` clones `main` from your `origin` remote, so your local
checkout does not matter. It checks that

* the version is `X.Y.Z` or `X.Y.ZrcN`,
* `docs/whats-new.md` has a non-empty section for it, dated for a
  release,
* it is newer than every existing release tag: `rc1 < rc2 < release`,
  so a release candidate after its release is refused,

then shows the commit it would tag, asks, and pushes the annotated tag
`v<version>`. `--yes` skips the question.

The tag starts `.github/workflows/release.yaml`, which checks the same
again, runs the whole CI pipeline, publishes the package to
[PyPI](https://pypi.org/project/grid-doctor/) and creates the GitHub
release with the changelog section as its text. A release also deploys
the documentation version `X.Y`. Release candidates are pre-releases:
`pip install grid-doctor` ignores them, `pip install --pre grid-doctor`
installs them, and the documentation stays as it is.

After a release, add the section of the next version at the top of
`docs/whats-new.md`, e.g. `## v2701.0.0 (unreleased)`.

To try the upload without releasing, run the release workflow by hand
("Run workflow" on the Actions page). It publishes the selected branch to
[TestPyPI](https://test.pypi.org/project/grid-doctor/) as `X.Y.Z.devN`.

PyPI and TestPyPI trust the workflow directly ([trusted
publishing](https://docs.pypi.org/trusted-publishers/)), so there is no
token to manage. Both have a publisher for `freva-org/grid-doctor`,
workflow `release.yaml`, with the environment `pypi` or `testpypi`.
