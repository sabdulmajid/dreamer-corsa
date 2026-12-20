"""Audit and fit on newly generated RISE recordings without changing archived evidence.

Use PYTHONPATH=python:. for this entry point. Give --runs the folder that
contains race01 through race04. See scripts/distill/fit.md for the full recipe.
"""
import argparse
from dataclasses import dataclass
import hashlib
import json
import multiprocessing
from pathlib import Path
import sys

from scripts.pace.prepare_motion import prepare


@dataclass(frozen=True)
class VerifiedManifest:
    """Process-local, immutable reference produced by a full source audit."""
    payload: bytes

    def read_bytes(self):
        return self.payload


def audit_new_runs(runs, output):
    # Never consume a manifest supplied by a caller or a preexisting NPZ.
    # Rebuild from the four original recordings, with video and policy replay.
    report = prepare(runs, output, fresh=True)
    if (report.get('audit_source') != 'fresh_full_replay_and_video_check' or
            report['track'] != 'rwanda_official_short' or report['split'] != 'train' or
            [e['file'] for e in report['episodes']] !=
            ['race01.npz', 'race02.npz', 'race03.npz', 'race04.npz']):
        raise ValueError('Expected four freshly audited RISE training episodes')
    snapshot = VerifiedManifest(json.dumps(report, sort_keys=True, allow_nan=False).encode())
    if report != json.loads((output/'manifest.json').read_bytes()):
        raise ValueError('Fresh audit does not match exported manifest')
    return snapshot


def _worker(name, snapshot, args):
    # Each child starts with a clean Python process. The training code still
    # compares the entire manifest and each NPZ digest against its reference.
    # Only the independent source of that reference differs on a fresh fit.
    from scripts.distill import fit_world, fit_camera, fit_actor, fit_probe, fit_check
    stages = dict(world=fit_world, camera=fit_camera, student=fit_actor, probe=fit_probe, check=fit_check)
    module = stages[name]
    fit_world.PROOF = snapshot
    sys.argv = [module.__file__, *map(str, args)]
    module.main()


PROFILES = {
    'balanced': ('limit/plan.json', 'a'),
    'late-brake': ('limit/plan.json', 'b'),
    'attack': ('limit/plan.json', 'c'),
    'early-brake': ('limit/followup.json', 'd'),
    'corner-exit': ('speed/plan.json', 'exit6'),
    'sprint': ('speed/plan.json', 'sprint6'),
}
# Continue to accept the four profile IDs used in archived recipes.
LEGACY = {key: name for name, (_, key) in PROFILES.items() if len(key) == 1}


def recipe(args):
    out = args.logdir
    motion = ['--motion', out/'data']
    references = [item for path in args.dataset for item in ('--dataset',path)]
    short = ['--updates','4'] if args.smoke else []
    stages = dict(
        world=motion + ['--source-run',args.source_run,'--logdir',out/'world']
                    + (['--passes','1'] if args.smoke else []),
        camera=motion + references + ['--logs',args.runs,'--output',out/'camera'] + short,
        student=motion + references + ['--source-run',out/'world','--camera',out/'camera',
                                       '--logdir',out/'student'] + short,
        probe=motion + ['--before',args.source_run,'--after',out/'world','--output',out/'probe.json'])
    if getattr(args,'pace',None):
        record, key = PROFILES[LEGACY.get(args.pace, args.pace)]
        plan = json.loads((Path(__file__).resolve().parents[2]/'evidence'/record).read_bytes())
        profile = plan['profiles'][key]
        for key, value in profile.items():
            stage = 'student' if key in ('throttle_gain','bend_accel') else 'camera'
            stages[stage] += ['--'+key.replace('_','-'), str(value)]
        for stage, field in [('camera','camera_updates'),('student','actor_updates')]:
            stages[stage] += ['--seed', str(plan['training_seed'])]
            if not args.smoke:
                stages[stage] += ['--updates',str(plan[field])]
    if not args.smoke:
        stages['check'] = motion + ['--world',out/'world','--output',out/'generalization.json']
    return stages


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=Path, required=True)
    parser.add_argument('--source-run', type=Path, required=True)
    parser.add_argument('--dataset', type=Path, required=True, action='append')
    parser.add_argument('--logdir', type=Path, required=True)
    parser.add_argument('--pace', choices=(*PROFILES, *LEGACY), help='RISE training profile')
    parser.add_argument('--smoke', action='store_true', help='One dynamics pass and four camera and actor updates')
    args = parser.parse_args()
    if len(args.dataset) != 4:
        parser.error('Pass all four original-game RISE reference datasets')
    args.logdir.mkdir(parents=True, exist_ok=False)
    print('Checking four RISE recordings and exporting transitions', flush=True)
    snapshot = audit_new_runs(args.runs, args.logdir/'data')
    context = multiprocessing.get_context('spawn')
    status = dict(kind='fresh_RISE_fit', smoke_only=args.smoke, pace=args.pace,
                  audited_manifest_canonical_sha256=hashlib.sha256(snapshot.payload).hexdigest(),
                  finished=[], driving_claim=False)
    record = args.logdir/'fresh.json'
    record.write_text(json.dumps(status,indent=2)+'\n')
    for name, flags in recipe(args).items():
        print('Running',name,flush=True)
        process = context.Process(target=_worker, args=(name, snapshot, flags))
        process.start()
        process.join()
        if process.exitcode != 0:
            raise RuntimeError(f'Failed {name} stage. Check the log above.')
        status['finished'].append(name)
        record.write_text(json.dumps(status,indent=2)+'\n')
    print('Verified fresh pipeline', args.logdir, flush=True)


if __name__ == '__main__':
    main()
