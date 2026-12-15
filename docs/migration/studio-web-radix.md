# P03 web experiment, 20261211-main-01

Staged only. The Studio f2dd65b675a577e1ebf332934c1a18a2d3e0fb5c web import remains unchanged.
Nine TSX consumers switched to equivalent namespace imports, including `Slot.Root`.
The lock pinned collapsible 1.2.1, dialog 1.3.1, radio-group 1.5.1, slot 1.5.0,
tabs 1.2.1, toggle 1.2.1 and toggle-group 1.2.1. Other retained packages kept their
versions, resolution URLs and integrity hashes. The stage rejects an existing
destination and a path under Studio. Both rejections were exercised.

| Linux x86-64, one sample | Studio | Direct modules |
|---|---:|---:|
| Production lock entries excluding root | 86 | 47 |
| All lock entries excluding root | 245 | 206 |
| Packages installed including development | 171 | 132 |
| node_modules apparent bytes, du -sb | 187373047 | 183385816 |
| Main JS bytes | 732068 | 732076 |
| Main JS gzip bytes, Python level 6 | 210060 | 211416 |
| Mesh worker JS gzip bytes, Python level 6 | 2559 | 2559 |
| npm ci seconds | 10.629 | 11.327 |
| Typecheck + build seconds | 9.691 | 9.136 |

Both clean installs used npm 11.21.3 under Node 24.24.0 with separate empty
caches and warned about esbuild's install script. Both builds passed under
Studio's documented Node major (22.24.0) with a Vite chunk warning above
500 kB. The first baseline attempt from an isolated web directory failed with
TS2307 because src/publicScans.ts imports the API catalog. Restoring that file
at its original relative path resolved the error. The staging tool preserves it.

## Repeat the experiment

1. Start at a clean repository root with Python, Node 22, npm and GNU `du`.
2. Set `NEW_DIR` to a new absolute path outside Studio under an existing parent.
3. Set `EMPTY_CACHE` to a separate empty npm cache directory.
4. Run the following commands. Staging updates only the copy and uses offline lock resolution.
5. Repeat installation and build on a disposable, unmodified Studio checkout with another empty cache.

Keep Node 22 throughout the next qualification campaign.

```sh
python tools/studio/studio_web_radix.py --studio studio "$NEW_DIR"
cd "$NEW_DIR/apps/web"
npm ci --cache "$EMPTY_CACHE" --no-audit --no-fund
du -sb node_modules
npm run build
python -c 'import pathlib,gzip; print([(f.name, f.stat().st_size, len(gzip.compress(f.read_bytes(), compresslevel=6, mtime=0))) for f in pathlib.Path("dist/assets").glob("*.js")])'
```

The baseline lock SHA-256 was
`36c62ef0c9e22d30816cf184eb4faeb07a2623293790d63e4049b6fcd2a7e57e`.
The staged lock SHA-256 was
`5443107e5731bd9ff91ae57c61e35bfc74269c750a4a7ca8d18e2aef2ba6bd09`.

The compressed main bundle grew by 1,356 bytes. Wall times are exploratory
and unpaired. Keep the aggregate in production pending Playwright interaction
and visual checks on the equivalent reference platform, including keyboard,
focus, ARIA and portal behavior. Startup, RSS, downloaded bytes and paired
performance remain unmeasured. Rollback consists of discarding the staged copy.
