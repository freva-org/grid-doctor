# Writing stores

Write HEALPix pyramids to Zarr stores on local disk or S3, and choose
storage options, chunk and shard sizes for them (`grid_doctor.io`).

## Writing a pyramid

::: grid_doctor.save_pyramid

To split the write across many jobs (one array-job element per time
range, say), see [Parallel writes](parallel.md).

## S3 options

::: grid_doctor.get_s3_options

## Chunks and shards

Chunk sizes balance the amount of data read for a small selection
against the number of objects in a store; shards bundle chunks into
fewer, larger objects.

::: grid_doctor.chunk_pyramid

::: grid_doctor.healpix_chunks

::: grid_doctor.healpix_shards
