"""MPI-parallel HEALPix pyramid conversion with YAC (``batch-grid-doctor``).

The batch tool converts a dataset into a flat HEALPix pyramid store, like
[`init_pyramid_store`][grid_doctor.init_pyramid_store] plus
[`write_pyramid_task`][grid_doctor.write_pyramid_task], but as one MPI job
in which YAC does the whole remapping:

- rank 0 reads the source and holds the whole source grid;
- every other rank (a *writer*) holds a contiguous, chunk-aligned range of
  nested HEALPix cells;
- YAC computes the weights distributed over all ranks and keeps them in
  memory (or reads them from the weights store), then applies them on the
  writers (``YAC_MAPPING_ON_TGT``) with a fractional mask for missing
  values;
- writers coarsen their range locally and write their own Zarr chunks;
  the few coarsest levels are gathered on one writer.

Run it with ``mpirun -n N batch-grid-doctor ...`` or
``mpirun -n N python -m grid_doctor.batch ...``.  It needs the ``batch``
extra (``yac`` and ``mpi4py``).  Nothing here is imported by
``grid_doctor`` itself: importing YAC initialises MPI.
"""
