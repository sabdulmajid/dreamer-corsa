"""Build a local corner-by-corner player from verified original-game recordings."""
import argparse
import json
from pathlib import Path
import re
from overlay import load_drive, digest, clock
from corsa_env import ROOT

def extract(folder, video, label, turns):
    drive = load_drive(folder)
    if (not drive.valid or drive.video_sha != digest(video)
            or not re.fullmatch(r'[a-zA-Z0-9_-]+\.mp4', video.name)):
        raise ValueError('Each driver needs the original MP4 from one valid lap')
    timed = [x for x in drive.frames if x.ms is not None]
    if any(b.distance < a.distance for a,b in zip(timed,timed[1:])):
        raise ValueError('Expected continuous forward progress')
    markers = [min(timed, key=lambda x: abs(x.distance - turn['sApprox'])) for turn in turns]
    return dict(file=video.name, label=label, model=drive.title, sensors=drive.sensors,
                lap=drive.result, sectors=[clock(ms) for ms in timed[-1].sectors],
                entry=timed[0].index, peak=round(max(t.speed for t in timed),1),
                at=[x.index for x in markers], turns=[round(x.speed,1) for x in markers],
                # This local player contains per-frame observations and should stay with the runs.
                samples=[[round(x.distance,1), round(x.speed,1), x.ms, round(x.throttle*100),
                    round(x.brake*100), round(x.steer*100)] for x in drive.frames])

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('folder',type=Path)
    ap.add_argument('--splits', type=Path, help='Use the first driver’s audited turn gaps in the shortcuts')
    ap.add_argument('--driver',nargs=3,action='append',required=True,metavar=('LABEL','RUN','MP4'))
    args=ap.parse_args()
    here=Path(__file__).resolve().parent
    turns=json.loads((ROOT/'vendor/librecorsa/public/tracks/rwanda_official_short/track_data.json').read_text())['turns']
    reference=json.loads((ROOT/'evidence/pace/board-profile.json').read_text())
    comparison=json.loads((ROOT/'evidence/pace/gap.json').read_text())
    data=dict(gaps=comparison['markers'],names=[t['name'] for t in turns], markers=[t['sApprox'] for t in turns],
              board=reference['speed_kmh_nearest_turn_markers_1_to_14'],
              runs=[extract(Path(run),args.folder/video,label,turns) for label,run,video in args.driver])
    source=(here/'player.html').read_text()
    if args.splits:
        splits=json.loads(args.splits.read_bytes())
        label, folder, _=args.driver[0]
        drive=load_drive(Path(folder))
        if (drive.log_sha!=splits['states_sha256'] or drive.checkpoint!=splits['checkpoint_sha256']
                or splits['lap_ms']!=drive.frames[-1].ms or len(splits['markers'])!=len(turns)+2
                or splits['board_lap_ms']!=reference['lap_ms']):
            raise ValueError('Turn comparison does not match the first driver or board')
        data['gaps']=[dict(marker=m['marker'],interval_delta_ms=m.get('vs_board_ms',0))
                      for m in splits['markers']]
        from html import escape
        source=source.replace('Motion 04 vs. V2 leader',escape(label)+' vs. V2 leader').replace(
            'The numbers 35 and 55 refer to training targets in metres per second. ',
            'Pace labels identify different camera and control fits. ').replace(
            'published Motion 04 run',escape(label)+' lap')
    payload=json.dumps(data,separators=(',',':'),allow_nan=False).replace('<',r'\u003c')
    (args.folder/'Watch-RISE.html').write_text(source.replace('/* laps */null',payload))
    print([(x['label'],x['lap'],x['peak']) for x in data['runs']])

if __name__=='__main__':
    main()
