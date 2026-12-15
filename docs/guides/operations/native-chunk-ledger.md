# Record encoded Zarr chunks for a resumable run

Use [ChunkLedger](../../../engine/include/wf/chunk_ledger.hpp) from `wf_workflow`.
The first database operation loads the system SQLite 3 shared library.
Keep the database on a local filesystem. Give each worker its own object and
connection. Workers can use the same ledger file.
Within one process, use a single SQLite implementation for each file.
Close readers that use a different SQLite build before accessing the cache.

Bind one ledger to a single source, metadata identity and chunk grid.
The caller checks that identity on resume. The historical `chunks(key, sha)`
table records only consumed keys and SHA-256 digests.

```cpp
using namespace wf::flow;
ChunkPins consume(const Path& ledger, const EncodedReader& read) {
    ChunkLedger pins({512,512,512}, {64,64,64}, "0");
    pins.bind_ledger(ledger, 16U << 20);
    return pins.capture_pins([&] {
        pins.chunk_batch([&] {
            auto encoded = pins.read_chunk("0/0.0.0", read);
            // Decode the bytes or use the authoritative fill value.
        });
    });
}
```

1. Pass the ZYX array shape and chunk dimensions. The optional array path
   has no leading or trailing slash. Use canonical decimal coordinates
   separated by a dot or slash. Out-of-grid keys fail before the read.
2. Call `bind_ledger` with a database path and optional byte quota.
   The quota reserves space for pages and a full rollback journal.
   All writers must use the same quota.
3. Supply a reader that returns encoded bytes before decompression.
   An empty byte string is present. Use `std::nullopt` for authoritative
   fill. Throw on other read errors. If the caller already has encoded
   bytes, call `record` directly.
4. Return the captured map to the coordinator. Call `merge_pins` on the
   coordinator ledger. A changed digest for an existing key stops the merge.
   Call `validate_used` with a fresh reader to recheck the recorded chunks.
5. Publish the consuming result only after the operations succeed.
   Discard the result after any exception.

Each capture charges the key length plus 192 bytes once per distinct key.
The maximum capture and merge budget is 16 MiB. A batch commits after 128 new
pins or when a new pin arrives after two seconds. It also commits at normal
scope exit. A failure rolls back the open transaction. Earlier commits remain
durable. Propagate exceptions out of the callback. Do not nest two captures
or two batches.

## Check a partial export

Call `verify_missing_ct` with the level receipt and a fresh reader.
For each key in `unavailable_ct_chunks`, a confirmed absence or a missing-file
error preserves the recorded status. Any returned payload invalidates it.
Other errors propagate. These checks cover individual reads. They cannot
guarantee that a remote volume stays unchanged between reads.

## Keep encoded cache entries available

Use `keep_cached` with the cache root, original source URL and chunk keys.
The operation advances the clock in `.vc_reader_cache.sqlite3` and marks the
selected existing payloads as newest. A missing cache or payload stays absent.
The cache budget can still evict promoted entries.

[Native tests](../../../engine/tests/chunk_ledger.cpp) cover concurrent writers,
quota and key errors, bounded capture, durable restart, interrupted batches,
conflicting pins, missing CT checks and cache promotion.
