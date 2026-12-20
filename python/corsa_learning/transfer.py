"""Freeze both actor identities and settings before evaluating any transfer venue."""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.parse import urlparse, parse_qs

from corsa_env import ROOT
from corsa_env.game_profiles import (TRAIN_APP_COMMIT, TRANSFER_PROFILE, VENUE_MANIFEST,
                                     transfer_venues)
from .common import source_provenance

PROTOCOL = ROOT / 'docs/protocols/transfer-v4.json'
MOTION = ROOT / 'evidence/pace/high-speed-data.json'


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def identity(run):
    from .evaluate import checkpoint_digest
    name = (run / 'ckpt/latest').read_text().strip()
    if not name or Path(name).name != name or name in ('.', '..'):
        raise ValueError('Invalid checkpoint name')
    source = read(run/'run.json')
    if (source['tracks'] != 'rwanda_official_short' or source['backend'] != 'game'
            or source['source']['simulator_commit'] != TRAIN_APP_COMMIT
            or source.get('actual_game_profile', {}).get('track_id') != source['tracks']):
        raise ValueError('Expected a RISE-only trained game checkpoint')
    return dict(checkpoint_id=name, checkpoint_sha256=checkpoint_digest(run/'ckpt'/name),
                training_sha256=digest(run/'run.json'), config_sha256=digest(run/'config.yaml'))


def validate_data(run):
    stages = [s for s in run['training_source_segments']
              if s.get('stage_type') == 'rise_motion_dynamics']
    if len(stages) != 1:
        raise ValueError('Missing or duplicated world-model adaptation')
    stage, = stages
    expected = read(MOTION)['episodes'][1:]
    if (stage['data'] != expected or stage['world_updates'] <= 0 or
            any(stage['before'][k] == stage['after'][k] for k in ('enc/', 'dyn/', 'dec/'))):
        raise ValueError('Unexpected motion training data or unchanged world model')


def validate_actor(run):
    history = run['training_source_segments']
    teacher, = [s['import'] for s in history if s.get('stage_type') == 'motion_training_import']
    camera = history[-1]['camera']
    episodes = read(MOTION)['episodes'][1:]
    original = read(ROOT/'evidence/pace/training-check-55.json')
    if (teacher['episodes'] != episodes or teacher['dataset_manifest_sha256'] != digest(MOTION)
            or camera['training_track'] != 'rwanda_official_short'
            or camera['motion_sha256'] != [e['sha256'] for e in episodes]
            or camera['dataset_manifest_sha256'] != original['dataset_manifest_sha256']
            or any(s['source']['simulator_commit'] != TRAIN_APP_COMMIT for s in history)
            or run['demonstration_policy_source'] != 'motion_distillation'):
        raise ValueError('Actor or camera used unregistered data')


def pins(source):
    if (source.get('project_has_uncommitted_changes') is not False
            or source.get('simulator_commit') != TRAIN_APP_COMMIT):
        raise ValueError('Use a clean evaluation revision')
    spec = read(PROTOCOL)
    tracks = transfer_venues()['tracks']
    if (spec['tests'] != [k for k,v in tracks.items() if v['role'] == 'test']
            or spec['exposed'] != [k for k,v in tracks.items() if v['role'] == 'exposed']):
        raise ValueError('Different venues or exposure status')
    return dict(protocol_sha256=digest(PROTOCOL), venues_sha256=digest(VENUE_MANIFEST),
                motion_manifest_sha256=digest(MOTION), evaluation_source=source)


def freeze(baseline, student, output):
    learners = dict(baseline=identity(baseline), student=identity(student))
    if (learners['baseline']['checkpoint_sha256'] != read(PROTOCOL)['frozen_baseline_sha256']
            or learners['student']['checkpoint_sha256'] == learners['baseline']['checkpoint_sha256']):
        raise ValueError('Expected the original Dreamer 55 baseline and a different student')
    validate_data(read(student/'run.json'))
    validate_actor(read(student/'run.json'))
    record = dict(status='frozen_before_transfer', learners=learners, **pins(source_provenance()))
    with output.open('x') as stream:
        json.dump(record, stream, indent=2)
        stream.write('\n')
    print('Frozen transfer', digest(output))


def authorize(args, checkpoint_hash, source):
    record, spec = read(args.heldout_protocol), read(PROTOCOL)
    query = parse_qs(urlparse(args.game_url or '').query)
    if (args.game_evaluation_profile != TRANSFER_PROFILE or record['status'] != 'frozen_before_transfer'
            or any(record[k] != v for k,v in pins(source).items())
            or any(getattr(args,k) != v for k,v in spec['settings'].items())
            or args.tracks not in spec['tests'] + spec['exposed']
            or query.get('track') != [args.tracks] or query.get('research') != ['1']):
        raise ValueError('Different venue, evaluation source or frozen settings')
    pair = record['learners']
    if (set(pair) != set(spec['policy_roles'])
            or pair['baseline']['checkpoint_sha256'] != spec['frozen_baseline_sha256']
            or pair['student']['checkpoint_sha256'] == pair['baseline']['checkpoint_sha256']):
        raise ValueError('Incorrect baseline or transfer roles')
    run = Path(args.checkpoint).resolve().parent
    selected = identity(run)
    if selected['checkpoint_sha256'] != checkpoint_hash:
        raise ValueError('Checkpoint changed during evaluation setup')
    role, = [k for k,v in record['learners'].items() if selected == v]
    if role not in spec['policy_roles']:
        raise ValueError('Unregistered transfer driver')
    if role == 'student':
        validate_data(read(run/'run.json'))
        validate_actor(read(run/'run.json'))
    return dict(record=record, declared_protocol=spec, role=role, sha256=digest(args.heldout_protocol))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('baseline', type=Path)
    p.add_argument('student', type=Path)
    p.add_argument('output', type=Path)
    a = p.parse_args()
    freeze(a.baseline, a.student, a.output)
