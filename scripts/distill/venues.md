# Prepare the LC26 transfer circuits

Use this app to test a frozen driver on separate LibreCorsa venues. The RISE training app stays unchanged. Each test runs in a new browser. The public [manifest](venues.json) records the game revision, file hashes, course lengths and evaluation roles.

| Course | Length | Role |
| --- | ---: | --- |
| Red Bull Ring Inner | 931.91 m | Previously exposed in v0.2.0. Exclude it from the new venue score. |
| Sachsenring Short | 1,520.29 m | Reserved for the new evaluation |
| Okayama Piper | 1,966.13 m | Reserved for the new evaluation |

Reserve every layout of each evaluation venue. Do not use its images, geometry or driving results to fit or select the driver. RISE Grand Prix shares a venue with RISE Short and cannot serve as a separate test venue.

## Stage a private app

Use a recursive checkout and the [local dependencies](../../docs/RUN_GAME.md), including Python 3.11, Git, Node 24, npm, tar, patch and GPU-enabled Chrome. Start from the project root. Use a new directory for the staged app.

```sh
export PATH="$PWD/node_modules/node/bin:$PATH"
mkdir -p runs
python scripts/distill/venues.py runs/transfer-app
npm --prefix runs/transfer-app ci
python scripts/distill/venues.py runs/transfer-app --verify
NEXT_PUBLIC_HOSTED_CONTENT=1 NEXT_PUBLIC_ONLINE_API='' NEXT_TELEMETRY_DISABLED=1 \
  npm --prefix runs/transfer-app run dev -- --hostname 127.0.0.1 --port 32923
```

The [installer](venues.py) exports the exact Git revision from the pinned submodule. A [small patch](venues.patch) adds the three profiles to the research bridge. It blocks reference driving on those courses. It keeps the car, rendering and physics source unchanged. The bridge labels all three profiles as test to enforce the same guard. The study separately identifies the already exposed venue.

The installer reads each course's metadata and two model files from the official LibreCorsa host. It rejects redirects, incorrect sizes and digest mismatches. A previously verified cache can supply some or all files. Add `--cache-public-dir path/to/public` to the first Python command for each cache. The installer checks cached bytes too. If a hosted file changes, recover an exact cached copy or define a new benchmark version.

[LibreCorsa credits](https://github.com/librecorsa/librecorsa/blob/db2ae4b0a8c8fd25ee3ecc0c6f17a64ff29a2580/CREDITS.md) identify Mitja Bonca for Okayama and Spielberg, and gunnar333 for Sachsenring. The hosted assets have separate terms. Keep the staged app, meshes and track files out of source control and public datasets.

## Check loading without driving

In a second terminal at the project root, set the installed Chrome path for your machine. The example uses macOS.

```sh
export CORSA_CHROME_PATH='/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'
node_modules/node/bin/node scripts/distill/venues-load.mjs 32923
```

The [check](venues-load.mjs) starts a fresh headless browser for each venue. It confirms the game rejected a reference reset, then resets the external driver at 5 m/s. No teacher or actor supplies an action. No image or pose leaves the browser. Each output row reports zero physics ticks and the camera, original meshes, physical sky and graphics profile. The check verifies the game's asset responses and hashes a second local read from each URL. It rejects game reporting requests. A successful check establishes that the circuit loads. Only a separate frozen-policy run can supply a driving result.
