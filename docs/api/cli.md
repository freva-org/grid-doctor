# Command line

The command-line interface exposes the main `grid_doctor` workflows for
use in scripts and batch processing environments.

## Entry point

::: grid_doctor.cli
    options:
      show_root_full_path: true
      members:
        - get_parser
        - setup_logging_from_args

## Logging

`-v` flags from [`get_parser`][grid_doctor.cli.get_parser] are applied by
`setup_logging_from_args`; outside the CLI, call `setup_logging` directly.

::: grid_doctor.setup_logging

## Versions for bug reports

[`show_versions`][grid_doctor.show_versions] prints what a bug report
needs: the versions of grid-doctor and its dependencies, how ESMF was
built and which `ESMF_RegridWeightGen` grid-doctor would run, and the
config files in use.

::: grid_doctor.show_versions
