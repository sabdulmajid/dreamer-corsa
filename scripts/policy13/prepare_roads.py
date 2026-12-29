"""Build the exact pilot and two transfer circuits with the pinned track converter."""
import argparse
import json
from pathlib import Path

from scripts.variants.generate import build, layout, sha, signature


# The manifest covers the split, parent, generator, game revision and all generated files.
MANIFEST = {
    130261: 'd534aecd79a513061cebe43814b2bb6927f12841d9831936a8bd9142ddc06e5f',
    130269: '251cc1d4d2c9b254d194f42c2d436392184a2c12aae366a236fff3951d5e4f27',
    130279: '060a0c7d84335516a9fb85b1bef2401d907a34c170c022878934be7f30a74d6f',
}


def prepare(folder):
    for seed, digest in MANIFEST.items():
        spec = layout(seed)
        track = folder/('dc_arc_'+signature(spec)[:16])
        if not track.exists():
            build(folder, spec)
        manifest = track/'manifest.json'
        if sha(manifest) != digest:
            raise ValueError(f'Manifest mismatch for seed {seed}. Check the converter and Python versions.')
        meta = json.loads(manifest.read_bytes())
        for file, expected in meta['files'].items():
            if sha(track/file) != expected:
                raise ValueError(f'Changed file: {track/file}')
        print(f"Verified {seed} ({meta['split']}) at {track}", flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    prepare(parser.parse_args().out)
