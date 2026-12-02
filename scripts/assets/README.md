# Fetch the original test-track assets

This command installs only the three audited official Spielberg files. It does not render the track, run a controller, or collect data.

Use Node 24. The target must be an existing `public/` directory in a separate LibreCorsa checkout. For the held-out research interface, pin that checkout to [`43c71201c9ba6c8f95012bb642b43c03614d50a5`](https://github.com/sabdulmajid/librecorsa/commit/43c71201c9ba6c8f95012bb642b43c03614d50a5). This extends the RISE training pin `01b8062a8b6348764b4994b88f5424a0497c1728`; it is based on upstream `db2ae4b0a8c8fd25ee3ecc0c6f17a64ff29a2580`. Preserve the training checkout and its submodule pin.

From the Dreamer Corsa repository root:

```sh
node scripts/assets/fetch-spielberg.mjs --public-dir /path/to/separate/librecorsa/public
```

An existing audited cache is optional. It must contain the same paths under its `public/` directory:

```sh
node scripts/assets/fetch-spielberg.mjs \
  --public-dir /path/to/separate/librecorsa/public \
  --cache-public-dir /path/to/cached/public
```

The command preserves these official URL paths:

| Path under `public/` | Exact bytes | SHA-256 |
| --- | ---: | --- |
| `tracks/spielberg_inner/track_data.json` | 85,856 | `ceef64e2f4e431223e5827453b3f6bc4e02a39983f0836500e15c62b8c947b76` |
| `tracks/spielberg/spielberg.shared.1502e47b.glb` | 27,079,444 | `9fbd960f93d449698da11cb5762529cdfe722e9c12cab5cefa78ccf83f4b3065` |
| `tracks/spielberg_inner/spielberg_inner.layout.1502e47b.glb` | 1,877,256 | `d7fcb32c72a8c6f7b7431755a509eafbf541a5128f8d2449da3bee0375338395` |

Each source is `https://librecorsa.org/` plus the listed path. Requests use a browser user-agent. No alternate host, redirect, or substitute asset is accepted. An absent cache file is fetched from the official host. A mismatched cache file causes an error.

The command checks byte count and SHA-256 before placement. It publishes each verified temporary file with an atomic, non-replacing hard link, then removes the temporary name. The target filesystem must support hard links. Verified existing files are skipped. A mismatched destination causes an error before any downloads or new placements. There is no force-overwrite option: inspect and move a conflicting file yourself before retrying. A failed run can leave already verified files from that run; a retry checks and skips them.

The hosted assets are separate from the source-code license. Upstream credits them as “Used with permission.” This command does not grant redistribution rights. Keep the downloaded binaries out of Git and release archives. See the [audited source metadata](../../evidence/actual-game-integration/asset-manifest.json).

For the pinned app, enable its hosted-content registry and disable online reporting with `NEXT_PUBLIC_HOSTED_CONTENT=1 NEXT_PUBLIC_ONLINE_API=''`. The app's `docs/research-bridge.md` gives the separate load-only check. Do not use the held-out venue for training or model selection.
