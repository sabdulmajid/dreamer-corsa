"""Privileged TRAIN-only road-center controller. Never use for actor evaluation.

The target uses the pinned RISE road center, not its optimized racing line.
Vehicle local +X points left; the external positive steering input turns right.
"""
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import numpy as np
from corsa_env import ROOT

SOURCE = 'actual_game_privileged_centerline_reference'
RECOVERY_SOURCE = SOURCE + '_with_lateral_target_pulses'
CONTROLLER_PATH = 'python/corsa_learning/centerline_teacher.py'
TRACK_PATH = 'public/tracks/rwanda_official_short/track_data.json'
TRACK_HASH = '3ca057f78bc6d5e0f217873cc8fa38e4809f932cc318c12097e7612571b9b79a'
SUGGESTION_SOURCE = 'python_train_centerline_held_40ms_v1'


@dataclass(frozen=True)
class CenterlineSettings:
    target_speed_mps: float = 20.
    lookahead_base_m: float = 3.
    lookahead_seconds: float = .4
    lateral_acceleration_mps2: float = 14.
    minimum_corner_speed_mps: float = 13.
    wheelbase_m: float = 3.4
    max_road_wheel_radians: float = float(np.deg2rad(270 / 14))
    understeer_gradient: float = .001
    yaw_gain: float = .5
    pedal_feedforward: float = .12
    speed_gain: float = .3
    lateral_pulse_m: float = 0.
    pulse_steps: int = 100
    pulse_interval: int = 350
    pulse_warmup: int = 250
    seed: int = 1000

    def __post_init__(self):
        if not all(np.isfinite(v) for v in asdict(self).values()):
            raise ValueError('Centerline settings must be finite')
        if not 18 <= self.target_speed_mps <= 21 or not 0 <= self.lateral_pulse_m <= 1.5:
            raise ValueError('Use TRAIN speed 18–21 m/s and lateral target amplitude 0–1.5 m')
        if not 1 <= self.pulse_steps < self.pulse_interval or min(self.pulse_warmup, self.seed) < 0:
            raise ValueError('Invalid centerline pulse schedule')


class CenterlineTeacher:
    def __init__(self, settings=None, root=ROOT):
        self.settings = settings or CenterlineSettings()
        path = Path(root) / 'vendor/librecorsa' / TRACK_PATH
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != TRACK_HASH:
            raise ValueError('Centerline controller permits only the pinned RISE TRAIN geometry')
        track = json.loads(raw)
        self.length = float(track['metadata']['lengthMeters'])
        self.distance = np.asarray([r['s'] for r in track['samples']], float)
        self.positions = np.asarray([r['p'] for r in track['samples']], float)
        self.tangents = np.asarray([r['t'] for r in track['samples']], float)
        self.widths = np.asarray([r['w'] for r in track['samples']], float)

    @property
    def policy_source(self):
        return RECOVERY_SOURCE if self.settings.lateral_pulse_m else SOURCE

    def profile(self):
        return {'controller': SUGGESTION_SOURCE, 'privileged': True, 'learned_driver': False,
            'track_id': 'rwanda_official_short', 'track_sha256': TRACK_HASH,
            'path': 'road_center_samples_p_not_racing_line_r', 'settings': asdict(self.settings),
            'pulse_schedule': 'alternating_sine_squared_lateral_target_v1',
            'native_teacher_calls': False, 'forced_pulse_actions_are_bc_targets': False}

    def sample(self, distance):
        s = float(distance) % self.length
        i = min(int(np.searchsorted(self.distance, s, side='right')) - 1, len(self.distance) - 1)
        j = (i + 1) % len(self.distance)
        end = self.distance[j] if j else self.length
        fraction = (s - self.distance[i]) / max(1e-9, end - self.distance[i])
        position = self.positions[i] * (1 - fraction) + self.positions[j] * fraction
        tangent = self.tangents[i] * (1 - fraction) + self.tangents[j] * fraction
        tangent /= np.linalg.norm(tangent)
        return position, tangent, float(self.widths[i] * (1 - fraction) + self.widths[j] * fraction)

    def lateral_target(self, index, episode_index):
        cfg = self.settings
        elapsed = index - cfg.pulse_warmup
        if not cfg.lateral_pulse_m or elapsed < 0 or elapsed % cfg.pulse_interval >= cfg.pulse_steps:
            return 0.
        sign = 1 if (cfg.seed + episode_index + elapsed // cfg.pulse_interval) % 2 == 0 else -1
        phase = (elapsed % cfg.pulse_interval + 1) / (cfg.pulse_steps + 1)
        return float(sign * cfg.lateral_pulse_m * np.sin(np.pi * phase) ** 2)

    def control(self, state, info, lateral_target=0.):
        if (info.get('track_id') != 'rwanda_official_short' or info.get('track_split') != 'train'
                or info.get('mode') != 'native_reference'):
            raise ValueError('Privileged centerline control is only allowed for RISE TRAIN references')
        cfg = self.settings
        speed = max(0., float(state['speed_mps']))
        lookahead = cfg.lookahead_base_m + cfg.lookahead_seconds * speed
        position, tangent, width = self.sample(info['track_s_m'] + lookahead)
        # Match the game's positive lateral direction and road sample binormal.
        binormal = np.asarray([-tangent[2], 0., tangent[0]])
        binormal /= np.linalg.norm(binormal)
        offset = float(np.clip(lateral_target, -max(0., width / 2 - 3), max(0., width / 2 - 3)))
        target = position + offset * binormal
        x, y, z, w = state['quaternion']
        left = np.asarray([1 - 2 * (y*y + z*z), 2 * (x*y + w*z), 2 * (x*z - w*y)])
        forward = np.asarray([2 * (x*z + w*y), 2 * (y*z - w*x), 1 - 2 * (x*x + y*y)])
        delta = target - np.asarray(state['position'])
        local_x, local_z = float(delta @ left), float(delta @ forward)
        curvature = 2 * local_x / max(1., local_x ** 2 + local_z ** 2)
        # Game yaw_rate is positive right; pursuit curvature is positive left.
        yaw_error = speed * curvature + state['yaw_rate']
        road_angle = (np.arctan(cfg.wheelbase_m * curvature)
            + cfg.understeer_gradient * speed * speed * curvature
            + cfg.yaw_gain * cfg.wheelbase_m / max(10., speed) * yaw_error)
        steer = -road_angle / cfg.max_road_wheel_radians
        # Preview the centerline curvature so braking precedes a tight bend.
        peak_curvature = 0.
        for preview in (0., 10., 20., 30.):
            _, a, _ = self.sample(info['track_s_m'] + preview)
            _, b, _ = self.sample(info['track_s_m'] + preview + 5)
            angle = np.arctan2(a[2] * b[0] - a[0] * b[2], a[0] * b[0] + a[2] * b[2])
            peak_curvature = max(peak_curvature, abs(float(angle)) / 5)
        target_speed = max(cfg.minimum_corner_speed_mps,
            min(cfg.target_speed_mps, np.sqrt(cfg.lateral_acceleration_mps2 / max(.0001, peak_curvature))))
        pedal = cfg.pedal_feedforward + cfg.speed_gain * (target_speed - speed)
        action = np.asarray(np.clip([steer, pedal], -1, 1), np.float32)
        return action, dict(target_lateral_m=offset, lookahead_m=lookahead,
            target_speed_mps=target_speed, curvature_left=curvature, target_position=target.tolist(),
            measured_lateral_m=float(info['lateral_offset_m']), road_width_m=width)

    def suggestion(self, state, info, index, episode_index):
        reference, reference_diagnostic = self.control(state, info)
        target = self.lateral_target(index, episode_index)
        action, diagnostic = self.control(state, info, target) if target else (reference.copy(), reference_diagnostic)
        teacher = {'source': SUGGESTION_SOURCE, 'tick': state['tick'], 'advances_physics': False,
            'privileged': True, 'action': reference.tolist(), 'native_teacher_called': False,
            'diagnostic': diagnostic, 'centerline_diagnostic': reference_diagnostic}
        return reference, action, float(action[0] - reference[0]), teacher, bool(target)
