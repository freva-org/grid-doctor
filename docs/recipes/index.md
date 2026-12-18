# Choosing a recipe

Each recipe takes one kind of data from the source files to a published
HEALPix pyramid, with the choices that matter for it: how the weights are
made, which remapping fits, how the levels are built and written. Pick
the one closest to your data; the examples show both the
[xarray accessor](../accessor.md) and the [function API](../functions.md).

| Recipe | Source data | Examples |
|--------|-------------|----------|
| [Structured grids](structured.md) | Regular and curvilinear lat/lon grids | ERA5, CMIP6 |
| [Unstructured grids](icon.md) | Triangular meshes | ICON |
| [Regional grids](regional.md) | Limited-area and rotated-pole domains | CORDEX |
| [Point data](point-data.md) | Swaths, stations, trajectories | EarthCARE MSI, station networks |
| [Large archives](large-archives.md) | Many variables, thousands of files each | An ERA5 or CMIP6 archive, with [reflow](https://reflow-hpc.org) |

Three recipes go deeper into topics the others touch:

- [Coarsening and averaging masked fields](averaging.md): how coarser
  levels are built from fields with missing values (ocean-only data,
  observation gaps), and how to compute unbiased means and area integrals
  from any level.
- [Chunks and shards](chunking.md): how the stores are chunked and
  sharded for fast reads, and how to tune it for maps or time series.
- [Parallel writes](parallel-writes.md): how a conversion too large for
  one job is split into independent array-job tasks, how the manifest
  makes that safe to resume and retry, and a complete
  [reflow](https://reflow-hpc.org) workflow for one dataset.

To read the published data, including stores without coordinate arrays,
see [Working with the data](../high-level-access.md).
