# Staging a pinned Zarr crop

`wf::flow::fetch_zarr(manifest, output, online)` stages the original encoded
chunks of one public Vesuvius CT array in a private POSIX directory. The
local result is a [Zarr v2 array](../../ref/native-arrays.md) with the original
full-volume coordinates and dimensions. Read the requested half-open box
with `load_crop`. Reading beyond the staged chunks fails. Include additional
intersecting chunks in the declared crop if interpolation needs a halo.

Network access defaults to off. For online transfers, configure CMake
with `-DWF_CURL=ON`. Build the executable with libcurl. Pass `--online`
to `sprezzatura fetch-zarr --config MANIFEST.json --output CACHE` or
set the API argument `online` to `true`.

The online build validates the HTTPS certificate and hostname.
The only accepted sources begin with
`s3://vesuvius-challenge-open-data/` or
`https://vesuvius-challenge-open-data.s3.amazonaws.com/` and identify an
array directory without a trailing slash. The fetcher requests all objects
from the listed HTTPS host. Redirects, query parameters, credentials in the URL
and arbitrary hosts are unsupported.

An offline build can verify previously
staged outputs. The [transport](../../../engine/src/workflow/fetch.cpp) uses `curl_multi` with HTTP/2 over TLS.
It keeps connections open, uses 512 KiB socket buffers and reserves space according to `Content-Length`.

By default, it transfers up to 32 chunks concurrently.
To change this limit, set `WF_FETCH_CONCURRENCY` to an integer in `1..128`.
The transport retries transient network errors and HTTP 429 or 5xx responses with exponential backoff.
It verifies SHA-256 digests and publishes files to disk in parallel.
It batches directory `fsync` calls.
It sets a
15-second connection timeout and a 300-second total timeout per object, and
accepts only HTTP status 200.

## Manifest

Supply SHA-256 values from trusted acquisition records. The digests cover
the original encoded bytes, including compression and metadata whitespace.
The following synthetic manifest matches the [offline test](../../../engine/tests/fetch.cpp).
The fixture URL does not refer to a dataset for download.

```json
{
  "schema": "sprezzatura-zarr-fetch-v1",
  "source": "s3://vesuvius-challenge-open-data/fixture.zarr/0",
  "zarray_sha256": "229a0f05aa94e188616620dcdd0c86c21897d21a13cdad32afec2ccc99df86c9",
  "lo_zyx": [0, 0, 1],
  "hi_zyx": [1, 2, 3],
  "max_bytes": 200,
  "chunks": {
    "0.0.0": "88d4266fd4e6338d13b845fcf289579d209c897823b9217da3e161936f031589",
    "0.0.1": "03ac674216f3e15c761ee1a5e255f067953623c8b388b4459e13f978d7c846f4"
  }
}
```

The inventory must cover exactly the chunk keys intersecting the box.
Slash-separated keys follow `.zarray` when specified there. The optional
`max_bytes` defaults to 8 GiB and counts `.zarray` and all encoded chunks,
including cached objects. The limits are 100,000 chunks, 16 MiB of JSON,
1 MiB for `.zarray` and 257 MiB per encoded chunk. This operation verifies
transport integrity. Numerical validation and physical registration are
separate.

## Publication and recovery

Use a new destination under a trusted private parent on Linux or macOS.
An interrupted run retains verified objects in an adjacent, manifest-bound
cache. Repeat the same request. The fetcher verifies cached objects
before reuse.

It fetches missing objects only in online mode. A hash
mismatch stops the request. The operation does not overwrite an existing
destination. For a damaged cache, keep its contents for diagnosis.
Stage the same request under a new parent.

The fetcher publishes the crop by atomic rename. The directory includes
the normalized manifest in `FETCH.json`. If the output exists, the same request checks its receipt, exact inventory and each hash.
It does not download data again. Treat the directory and its manifest as immutable. The arrays
reader can load local data outside this fetcher, so authenticate the
manifest independently before you trust its provenance record.
