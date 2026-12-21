"""Add telemetry and replay audio to the full North Loop repeat."""

import argparse
import json
from pathlib import Path

from PIL import ImageDraw

from scripts.matrix8.pace_results import verify
from scripts.matrix8.results import check, read
from scripts.pace import overlay
from scripts.showcase.mux import mux
from scripts.transfer6.video import load, panel


def build(folder, output):
    repeat = read('matrix8/pace/repeats.json')
    verify(read('matrix8/pace/development.json'), repeat)
    audit = repeat['attempts']['north']['audit']
    check(json.loads((folder / 'audit.json').read_bytes()) == audit and audit['native_valid_lap'],
          'Expected the recorded North Loop repeat')
    drive, infos = load(folder)
    count = len(infos)

    def render():
        camera = overlay.decode(drive, 0, count)
        for frame, reading, info in zip(camera, drive.frames, infos, strict=True):
            band = panel(drive.evidence, reading, info)
            # Replace the original first-attempt label, leaving the entire camera untouched.
            draw = ImageDraw.Draw(band)
            draw.rectangle((700, 6, 1028, 41), fill=overlay.BG)
            overlay.text(draw, 722, 26, 'Repeat   /   +2 m/s target', 21, limit=290)
            yield overlay.compose([frame], band, 76)

    silent = folder / 'repeat.mp4'
    if any(p.exists() for p in (output, output.with_suffix('.json'), silent, silent.with_suffix('.json'))):
        raise FileExistsError('Use new paths for the edit and final film')
    overlay.encode(silent, render())
    labels = dict(name='North Loop', driver='Road-edge guidance with a 2 m/s higher cruise target',
                  frames=count, fps=overlay.FPS, original_sha256=overlay.digest(drive.video),
                  output_sha256=overlay.digest(silent), audit_sha256=overlay.digest(folder/'audit.json'),
                  verification=overlay.verify(silent, render(), count))
    silent.with_suffix('.json').write_text(json.dumps(labels, indent=2)+'\n')
    result = mux(silent, folder / 'engine.m4a', output, drive.video)
    output.with_suffix('.json').write_text(json.dumps(result, indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    build(args.folder, args.output)
