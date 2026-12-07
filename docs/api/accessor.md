# xarray accessors

`import grid_doctor` registers `ds.gd` on every `xarray.Dataset` and
`dt.gd` on every `xarray.DataTree`.  Each method calls the function of the
same name, documented on the other pages of this reference; the
[Working with xarray](../accessor.md) page shows them in use.

## Datasets: `ds.gd`

::: grid_doctor.xarray_accessor.DatasetAccessor
    options:
      show_root_heading: false
      members_order: source

## Pyramids as DataTrees: `dt.gd`

::: grid_doctor.xarray_accessor.DataTreeAccessor
    options:
      show_root_heading: false
      members_order: source
