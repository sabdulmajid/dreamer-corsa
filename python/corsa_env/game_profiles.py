"""Pinned actual-game test assets and the small allowed venue-only difference."""
import copy
import hashlib
import subprocess
from pathlib import Path

TRAIN_APP_COMMIT = '910669354127b71c3905c8cae0d31aefb695532a'
HELDOUT_APP_COMMIT = '47db3940edf4cdb6ff3582a185070c948f8a32ac'
HELDOUT_PROFILE = 'spielberg_inner_test_v1'
HELDOUT_TRACK = 'spielberg_inner'
HELDOUT_TRACK_PROFILE = {'venue_id': 'spielberg', 'layout_id': HELDOUT_TRACK,
                         'split': 'test', 'native_reference_allowed': False}
ALLOWED_VENUE_DIFFERENCES = ('track_id', 'fidelity.actual_track_id', 'fidelity.authored_track_children')
EXPECTED_SKY = {'physical_sky_exists': True, 'atmosphere_ready': True,
                'blue_noise_ready': True, 'physical_sky_showing': True, 'cloud_seed': 0}
HELDOUT_FILES = {
    'src/lib/research/bridge.ts': '02952c867c2cd86f9176ee18d29cb0b95eecf67941f77307f533f63e09db8320',
    'src/lib/drive-session.ts': 'f504a31376d9005652c08f2c50d13f4a94abc4fad94767c95bfec5cbe95f630b',
    'src/lib/render/physical-sky.ts': 'a61dc36c3daf3c90e219fb9d1587ee36c40a713b6b9ad760adcadf561c48f16b',
    'src/lib/sim/f12026-car/F12026CarSim.ts': 'fb3ca214c112a8947fc472a817e0240cbeadcf03c413d7c8a7a7111817436b14',
    'src/lib/sim/f12026-car/VehiclePhysics.ts': 'c1e0c46657ac92009e9f3a40703cb84402a9f9b5296684f7c72c77356adcb9c5',
    'public/cars/f12026/model/f12026.glb': '573d77d7f511e5c32bf55d82c1f8b98a2d1f197349c7f4f2fecce5b78328d553',
    'public/tracks/spielberg_inner/track_data.json': 'ceef64e2f4e431223e5827453b3f6bc4e02a39983f0836500e15c62b8c947b76',
    'public/tracks/spielberg/spielberg.shared.1502e47b.glb': '9fbd960f93d449698da11cb5762529cdfe722e9c12cab5cefa78ccf83f4b3065',
    'public/tracks/spielberg_inner/spielberg_inner.layout.1502e47b.glb': 'd7fcb32c72a8c6f7b7431755a509eafbf541a5128f8d2449da3bee0375338395',
}


def verify_heldout_app(app_root):
    if not app_root:
        raise ValueError('Held-out evaluation requires an explicit isolated --game-app-root')
    root = Path(app_root).resolve()
    for name, expected in HELDOUT_FILES.items():
        digest = hashlib.sha256()
        with (root / name).open('rb') as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b''):
                digest.update(block)
        if digest.hexdigest() != expected:
            raise ValueError(f'Held-out app source or asset differs from its pin: {name}')
    commit = None
    if (root / '.git').exists():
        commit = subprocess.check_output(['git', '-C', str(root), 'rev-parse', 'HEAD'], text=True).strip()
        if commit != HELDOUT_APP_COMMIT:
            raise ValueError('The isolated held-out app checkout has the wrong commit')
        if subprocess.check_output(['git', '-C', str(root), 'status', '--porcelain', '--untracked-files=no'], text=True).strip():
            raise ValueError('The isolated held-out app has tracked source changes')
    return {'expected_app_commit': HELDOUT_APP_COMMIT, 'observed_git_commit': commit,
        'verification': 'Pinned code and asset SHA256; Git HEAD and tracked cleanliness when Git is present',
        'required_build_environment': {'NEXT_PUBLIC_HOSTED_CONTENT': '1', 'NEXT_PUBLIC_ONLINE_API': ''},
        'files_sha256': dict(HELDOUT_FILES), 'track_profile': dict(HELDOUT_TRACK_PROFILE)}


def validate_evaluation_profile(training, observed, evaluation_profile='training'):
    if not training or not observed:
        raise ValueError('Actual-game evaluation requires its saved training profile')
    expected = copy.deepcopy(training)
    if evaluation_profile == HELDOUT_PROFILE:
        if (training.get('track_id') != 'rwanda_official_short'
                or observed.get('track_id') != HELDOUT_TRACK
                or training.get('fidelity', {}).get('actual_track_id') != 'rwanda_official_short'
                or observed.get('fidelity', {}).get('actual_track_id') != HELDOUT_TRACK
                or observed.get('fidelity', {}).get('authored_track_children', 0) <= 0):
            raise ValueError('Expected RISE training and declared Spielberg test profiles')
        expected['track_id'] = HELDOUT_TRACK
        expected['fidelity']['actual_track_id'] = HELDOUT_TRACK
        expected['fidelity']['authored_track_children'] = observed['fidelity']['authored_track_children']
    elif evaluation_profile != 'training':
        raise ValueError('Unknown actual-game evaluation profile')
    if expected != observed:
        raise ValueError('Actual-game evaluation changed camera, car, graphics, setup, controls or physics')
