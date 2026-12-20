"""Observations and controls from the actual LibreCorsa DriveSession canvas."""
import base64
import os
import numpy as np
from . import ROOT
from .game_profiles import TRANSFER_PROFILE, TRANSFER_TRACKS, verify_transfer_app
from .env import CorsaEnv
from .transport import JsonProcess, node_binary
from .game_profiles import HELDOUT_PROFILE, HELDOUT_TRACK, HELDOUT_TRACK_PROFILE, EXPECTED_SKY, verify_heldout_app

GAME_TRACK = 'rwanda_official_short'
GAME_ENVIRONMENT = 'actual_librecorsa_drive_session_v1'


class GameEnv(CorsaEnv):
    def __init__(self, seed=0, tracks=(GAME_TRACK,), size=64, max_steps=30000,
                 game_url=None, mode='agent', bridge=None, root=ROOT,
                 random_start=False, initial_speed_mps=5., evaluation_profile='training',
                 game_app_root=None, allow_test_actions=False, **kwargs):
        if evaluation_profile not in ('training', HELDOUT_PROFILE, TRANSFER_PROFILE):
            raise ValueError('Unknown actual-game evaluation profile')
        self.evaluation_profile = evaluation_profile
        self.transfer = evaluation_profile == TRANSFER_PROFILE
        self.is_heldout = self.transfer or evaluation_profile == HELDOUT_PROFILE
        track = HELDOUT_TRACK if self.is_heldout else GAME_TRACK
        if self.transfer:
            if len(tracks) != 1 or tracks[0] not in TRANSFER_TRACKS:
                raise ValueError('Expected a single declared transfer track')
            track = tracks[0]
        if tuple(tracks) != (track,) or size != 64 or random_start:
            raise ValueError('Actual-game profile requires its declared track, 64px RGB, and native fixed resets')
        if mode not in ('agent', 'native_reference'):
            raise ValueError('Actual-game mode must be agent or native_reference')
        if self.is_heldout and (mode != 'agent' or initial_speed_mps != 5.):
            raise ValueError('Held-out profile permits external evaluation only, with the frozen 5 m/s reset')
        if allow_test_actions and not self.is_heldout:
            raise ValueError('Test action permission only applies to the declared held-out profile')
        self.allow_test_actions = bool(allow_test_actions)
        self.app_source = (verify_transfer_app(game_app_root, track) if self.transfer else
                           verify_heldout_app(game_app_root) if self.is_heldout else None)
        self.track_profile = self.app_source['track_profile'] if self.transfer else HELDOUT_TRACK_PROFILE
        if kwargs.get('renderer_url'):
            raise ValueError('Actual game cannot use the separate synthetic renderer')
        super().__init__(seed=seed, tracks=tracks, size=size, max_steps=max_steps,
            backend='sim', mode='agent', bridge=bridge, root=root,
            initial_speed_mps=initial_speed_mps)
        self.backend, self.mode = 'game', mode
        self.game_url = game_url or os.environ.get('CORSA_GAME_URL')
        self.episode_id = None
        self.profile = None
        self.track_id = track
        self.last_transition = None
        self.last_teacher_response = None

    def _connect(self):
        if self.bridge is None:
            if not self.game_url:
                raise ValueError('Set --game-url or CORSA_GAME_URL to the actual local app')
            self.bridge = JsonProcess([node_binary(self.root),
                'scripts/compute/game_bridge.mjs', '--url', self.game_url], self.root, timeout=240)
            ready = self.bridge.receive()
            if ready.get('type') != 'ready' or ready.get('backend') != 'actual_librecorsa_app':
                self.bridge.close()
                self.bridge = None
                raise RuntimeError('Expected the actual app bridge readiness record')

    def _validate(self, result, reset, control):
        state, info, frame = result['state'], result['info'], result['image']
        if (info.get('environment') != GAME_ENVIRONMENT or info.get('vehicle') != 'lc26'
                or info.get('track_id') != self.track_id
                or info.get('renderer') != 'original_DriveSession_WebGL_postFX'
                or info.get('camera') != 'tv_pod'):
            raise RuntimeError('Observation is not from the declared native game profile')
        if self.is_heldout and (info.get('track_profile') != self.track_profile
                or info.get('assets_ready') is not True):
            raise RuntimeError('Held-out venue, layout, split or native asset readiness mismatch')
        if self.transfer and abs(info['track_length_m'] - self.app_source['length_m']) > .01:
            raise RuntimeError('Course length differs from transfer manifest')
        required_false = ('ai_autopilot', 'auto_recovery_enabled', 'native_ai_execution_enabled', 'human_input_enabled')
        if any(info.get(key) is not False for key in required_false):
            raise RuntimeError('An undeclared controller, recovery feature, or racing line is active')
        if (info.get('main_thread') is not True or info.get('physics_advances_only_on_step') is not True
                or info.get('action_dt') != .04 or info.get('physics_dt') != .002):
            raise RuntimeError('Actual-game clock differs from the fixed-step contract')
        fidelity = info.get('fidelity', {})
        sky = fidelity.get('sky', {})
        if (sky != EXPECTED_SKY or type(sky.get('cloud_seed')) is not int
                or any(sky.get(key) is not True for key in EXPECTED_SKY if key != 'cloud_seed')):
            raise RuntimeError('Original physical sky must be ready with the declared fixed cloud seed before observation')
        if (fidelity.get('original_car_mesh_loaded') is not True
                or fidelity.get('original_track_mesh_loaded') is not True
                or fidelity.get('procedural_fallback_visible') is not False
                or fidelity.get('authored_track_children', 0) <= 0
                or fidelity.get('racing_line_visible') is not False
                or fidelity.get('actual_main_thread') is not True
                or fidelity.get('actual_car_id') != 'lc26'
                or fidelity.get('actual_track_id') != self.track_id):
            raise RuntimeError('Original game assets or renderer fidelity checks failed')
        graphics = fidelity.get('configured_graphics', {})
        effective = fidelity.get('effective_graphics_plan', {})
        if (graphics.get('quality') != 'high' or graphics.get('autoQuality') is not False
                or graphics.get('renderScale') != 1
                or any(effective.get(key) != expected for key, expected in
                    [('quality', 'high'), ('renderScale', 1), ('reflections', True),
                     ('msaa', True), ('bloom', True), ('shadows', 'full')])
                or (fidelity.get('canvas_width'), fidelity.get('canvas_height'),
                    fidelity.get('pixel_ratio')) != (1280, 720, 1)):
            raise RuntimeError('Actual game must keep the declared High graphics preset')
        if (info.get('native_physics_ticks') != state['tick']
                or abs(info.get('native_physics_time_ms', -1) - state['sim_time'] * 1000) > 1e-6):
            raise RuntimeError('Reported time differs from actual native physics execution')
        expected_controller = 'external_agent' if self.mode == 'agent' else 'native_planner_reference'
        if (info.get('mode') != self.mode or info.get('controller_kind') != expected_controller
                or info.get('teacher_enabled') is not (self.mode == 'native_reference')
                or info.get('teacher_recommendations_allowed') is not (self.mode == 'native_reference')):
            raise RuntimeError('Teacher isolation or controller identity mismatch')
        if state['step_id'] != self.elapsed or state['tick'] != self.elapsed * 20:
            raise RuntimeError('Actual-game step/tick mismatch')
        if abs(state['sim_time'] - self.elapsed * .04) > 1e-9:
            raise RuntimeError('Actual-game simulation time mismatch')
        if reset:
            if state['episode_id'] == self.episode_id:
                raise RuntimeError('Reset did not create a new native episode')
            self.episode_id = state['episode_id']
        elif state['episode_id'] != self.episode_id:
            raise RuntimeError('Native episode changed without reset')
        if any(frame.get(key) != state[key] for key in ('episode_id', 'step_id', 'tick')):
            raise RuntimeError('Stale native-canvas frame')
        if (frame.get('width'), frame.get('height'), frame.get('channels'), frame.get('dtype')) != (64, 64, 3, 'uint8'):
            raise RuntimeError('Unexpected native-canvas observation shape')
        if frame.get('resize') != 'whole_native_canvas_bilinear':
            raise RuntimeError('Undeclared policy-image processing')
        if not reset:
            applied = info.get('applied_controls_per_tick', [])
            if info.get('requested_action_held_for_ticks') != 20 or len(applied) != 20:
                raise RuntimeError('Missing held-action physics history')
            for offset, row in enumerate(applied):
                if (row['tick'] != state['tick'] - 19 + offset
                        or not np.array_equal(np.asarray(row['requested_action'], np.float32), control)):
                    raise RuntimeError('A physics tick did not execute the declared held external action')
            if not np.array_equal(np.asarray(state['requested_action'], np.float32), control):
                raise RuntimeError('Native state records a different external action')
        profile = {key: info.get(key) for key in ('environment', 'vehicle', 'track_id',
            'renderer', 'camera', 'action_dt', 'physics_dt')}
        profile['fidelity'] = {key: fidelity.get(key) for key in (
            'original_car_mesh_loaded', 'original_track_mesh_loaded', 'procedural_fallback_visible',
            'authored_track_children', 'canvas_width', 'canvas_height', 'pixel_ratio',
            'configured_graphics', 'effective_graphics_plan', 'actual_car_id', 'actual_track_id', 'sky')}
        setup = fidelity.get('driving_setup', {})
        profile['driving_setup'] = {key: value for key, value in setup.items() if key != 'fuelKg'}
        if self.profile is not None and profile != self.profile:
            raise RuntimeError('Native observation or control profile changed within the environment')
        self.profile = profile
        raw = base64.b64decode(frame['rgb_base64'], validate=True)
        if len(raw) != 64 * 64 * 3:
            raise RuntimeError('Invalid native RGB length')
        return np.frombuffer(raw, np.uint8).reshape(64, 64, 3).copy()

    def step(self, action):
        reset = bool(action['reset']) or self.done
        if self.is_heldout and not reset and not self.allow_test_actions:
            raise RuntimeError('Held-out software checks permit reset only; freeze the test protocol before actions')
        control = np.asarray(action['action'], np.float32)
        if control.shape != (2,) or not np.isfinite(control).all():
            raise ValueError('Expected finite [steer, signed pedal]')
        control = np.clip(control, -1, 1)
        self._connect()
        if reset:
            self.episode += 1
            self.elapsed = 0
            self.last_teacher_response = None
            self.reset_seed = self.seed + self.episode
            result = self.bridge.request('reset', seed=self.reset_seed,
                initial_speed_mps=self.initial_speed_mps, max_steps=self.max_steps, mode=self.mode)
        else:
            self.elapsed += 1
            result = self.bridge.request('step', action=control.tolist())
        self.last_transition = {**result, 'image': {
            key: value for key, value in result.get('image', {}).items() if key != 'rgb_base64'}}
        image = self._validate(result, reset, control)
        self.state, self.info = result['state'], result['info']
        terminated = bool(result['terminated']) and not reset
        truncated = bool(result['truncated'])
        self.done = terminated or truncated
        self.info = {**self.info, 'backend': 'game', 'track_split': (
            self.app_source['role'] if self.transfer else 'test' if self.is_heldout else 'train'),
            'venue_id': self.track_profile['venue_id'] if self.is_heldout else 'rise_motordrome', 'reset_index': self.episode,
            'reset_seed': self.reset_seed, 'reset_seed_method': 'native_full_reset_v1',
            'adapter_time_limit': False}
        obs = {'image': image,
            'proprio': np.asarray([self.state['speed_mps'], self.state['yaw_rate']], np.float32),
            'reward': np.float32(0 if reset or self.transfer else result['reward']),
            'is_first': np.bool_(reset), 'is_last': np.bool_(self.done),
            'is_terminal': np.bool_(terminated)}
        if any(not np.isfinite(value).all() for value in obs.values()):
            raise RuntimeError('Non-finite native-game observation')
        return obs

    def teacher_action(self):
        if self.is_heldout or self.mode != 'native_reference' or self.done:
            raise RuntimeError('Teacher suggestion is only available during reference collection')
        result = self.bridge.request('teacher_action')
        self.last_teacher_response = result
        action = np.asarray(result['action'], np.float32)
        if (result.get('tick') != self.state['tick'] or result.get('advances_physics') is not False
                or result.get('privileged') is not True
                or result.get('source') != 'native_autopilot_recommendation_held_40ms'
                or action.shape != (2,) or not np.isfinite(action).all() or np.any(np.abs(action) > 1)):
            raise RuntimeError('Invalid native teacher suggestion or action clock')
        return action

    def capture_native(self):
        result = self.bridge.request('capture')
        if any(result.get(key) != self.state[key] for key in ('episode_id', 'step_id', 'tick')):
            raise RuntimeError('Full-resolution capture differs from the policy observation')
        prefix = 'data:image/png;base64,'
        if not result.get('png_data_url', '').startswith(prefix):
            raise RuntimeError('Expected lossless native-canvas PNG')
        return base64.b64decode(result['png_data_url'][len(prefix):], validate=True)
