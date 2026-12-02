# Original generated circuits

`generate.py` writes original circuit source and converts it with the pinned LibreCorsa tools. It needs no Blender, hosted track, downloaded texture, or imported scenery. The XML uses the Speed Dreams track format. All dimensions, surface colours, and barriers are defined in the new source file.

The initial pack has three geometries:

| Track ID | Family | Split | Length |
| --- | --- | --- | --- |
| `oval_train_001` | Oval | Train | 494.32 m |
| `oval_validation_101` | Oval | Validation | 457.80 m |
| `rect_test_1001` | Rounded rectangle | Test | 617.74 m |

These are pipeline assets and an initial transfer test. One excluded track is insufficient for a general claim about driving on unseen tracks. The test shape must not enter training replay or checkpoint selection. Reference-controller checks only validate track mechanics. Expand training with new seeds and use separate validation seeds before a final test campaign. Geometry, parent source hash, and split must stay together in each manifest. Appearance variants of one layout must keep that layout's split.

The oval contains two straights and two 180-degree arcs. The rounded rectangle contains four straights and four 90-degree arcs. Straight lengths and bend radius vary by seed. Width is 12 m. All v1 tracks are flat with zero banking and left turns. This is a deliberately narrow initial curriculum. S-curves, right turns, elevation, varied grip, traffic, and imported track transfer are later experiments, not supported diversity claims.

## Rebuild or add tracks

Existing committed assets need no Python dependencies at training time. To generate new assets, use an isolated Python environment. Generation was verified with Python 3.13.7 and the lock file below. The upstream converter recommends Python 3.14; that version has not been checked here.

```sh
python3.13 -m venv .venv-tracks
.venv-tracks/bin/python -m pip install -r tools/tracks/requirements-lock.txt

.venv-tracks/bin/python tools/tracks/generate.py \
  --family oval --seed 1 --id oval_train_001 --split train

.venv-tracks/bin/python tools/tracks/generate.py \
  --family rounded_rectangle --seed 1001 --id rect_test_1001 --split test
```

New IDs can use other seeds and `train`, `validation`, or `test` splits. Existing IDs are immutable: the script reuses matching, checksum-verified files and rejects changed source, split, or files. Keep training and final test generation separate. Do not add a test seed to a training list to obtain a successful result.

Validate a new generated track before use:

```sh
TSX_TSCONFIG_PATH=packages/sim-runner/tsconfig.json \
  ./node_modules/node/bin/node --import tsx tools/tracks/validate.ts TRACK_ID
```

This checks collider coverage and a complete privileged reference-controller lap. It writes that explicitly labelled result into the track validation file. It does not train Dreamer. `oval_validation_101` is reserved for checkpoint selection; `rect_test_1001` is reserved for final transfer evaluation.

The script runs these existing upstream converters internally:

1. `scripts/tracks/extract_sd_track.py --no-scenery` reads the original XML and emits geometry plus road, grass, and barrier colliders.
2. `scripts/tracks/build_blender_track.py --no-line-opt --no-compress --no-register` builds track metadata and the GLB. Despite its name, this command accepts an existing GLB and does not launch Blender.

A content-derived temporary ID prevents an upstream line-reuse path from retaining an unrelated racing line. The script removes only that exact generated temporary directory before conversion. It does not register tracks in upstream source. Intermediate files and converter logs live in `work/track-build`. Temporary upstream outputs live in the ignored `vendor/librecorsa/public/tracks` directory. Neither location is a source asset.

## Outputs and validation

Each `assets/tracks/<track_id>` directory contains original XML, the parameter JSON, conversion settings, `track.glb`, `track_data.json`, `manifest.json`, `validation.json`, and a license notice. The manifest records the source hash, file SHA256 values, generator version, seed, family, split, Python version, and converter commit. Raw geometry length and rounded metadata length can differ slightly.

Generation checks closure within 1 mm and absence of missing external textures. The analytic families are non-intersecting by construction. The simulator reset separately checks named road colliders at center and lateral samples. `tests/sim/smoke.ts` verifies a complete reference-controller lap on the initial two shapes and records that result in each validation file. A new generated track still needs collider and physics validation before use. The two valid reference laps are not learned-policy results.

The new layout source and generated geometry are marked `CC0-1.0`. The converter retains its upstream license. The project keeps the pinned LibreCorsa source and license notices separately. No existing Speed Dreams circuit, hosted LibreCorsa car model, RISE asset, or downloaded texture is included in this pack.
