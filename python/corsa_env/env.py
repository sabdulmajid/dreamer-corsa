"""Native embodied.Env. No map, teacher action, or privileged state enters policy."""
import uuid
import numpy as np
import elements
import embodied
from . import ROOT
from .transport import JsonProcess, Renderer, node_binary
from .reset import mixed_episode_seed, RESET_SEED_METHOD


class CorsaEnv(embodied.Env):
    def __init__(self, seed=0, tracks=('oval_train_001',), size=64,
                 max_steps=3000, renderer_url=None, backend='sim', mode='agent',
                 bridge=None, renderer=None, root=ROOT, random_start=False,
                 initial_speed_mps=5.):
        if backend not in ('sim', 'mock'):
            raise ValueError(backend)
        if size not in (64, 128):
            raise ValueError('Sensor size must be 64 or 128')
        if mode not in ('agent', 'teacher'):
            raise ValueError(mode)
        self.seed, self.tracks, self.size = seed, tuple(tracks), size
        self.max_steps, self.backend, self.mode = max_steps, backend, mode
        self.env_id = str(uuid.uuid4())
        self.episode, self.elapsed, self.done = -1, 0, True
        self.bridge, self.renderer = bridge, renderer
        self.root, self.renderer_url = root, renderer_url
        self.random_start, self.initial_speed_mps = random_start, initial_speed_mps
        self.state, self.info = {}, {}

    @property
    def obs_space(self):
        return {
            'image': elements.Space(np.uint8, (self.size, self.size, 3)),
            'proprio': elements.Space(np.float32, (2,)),
            'reward': elements.Space(np.float32),
            'is_first': elements.Space(bool),
            'is_last': elements.Space(bool),
            'is_terminal': elements.Space(bool),
        }

    @property
    def act_space(self):
        return {'action': elements.Space(np.float32, (2,), -1, 1),
                'reset': elements.Space(bool)}

    def _connect(self):
        if self.bridge is None:
            self.bridge = JsonProcess([
                node_binary(self.root), '--import', 'tsx',
                'packages/sim-runner/server.ts'], self.root,
                env={'TSX_TSCONFIG_PATH': 'packages/sim-runner/tsconfig.json'})
        if self.renderer is None:
            self.renderer = Renderer(self.root, self.renderer_url)

    def step(self, action):
        reset = bool(action['reset']) or self.done
        control = np.asarray(action['action'], dtype=np.float32)
        if control.shape != (2,) or not np.isfinite(control).all():
            raise ValueError('Expected finite action [steer, signed pedal]')
        control = np.clip(control, -1, 1)
        if reset:
            self.episode += 1
            self.elapsed = 0
            track_rng = np.random.default_rng(mixed_episode_seed(self.seed, self.episode, 1))
            self.track_id = self.tracks[int(track_rng.integers(len(self.tracks)))]
            self.reset_seed = (mixed_episode_seed(self.seed, self.episode)
                               if self.random_start else self.seed + self.episode)
        else:
            self.elapsed += 1
        if self.backend == 'mock':
            result, image = self._mock(reset, control)
        else:
            self._connect()
            if reset:
                result = self.bridge.request('reset', seed=self.reset_seed,
                    track_id=self.track_id, mode=self.mode, max_steps=self.max_steps,
                    random_start=self.random_start, initial_speed_mps=self.initial_speed_mps)
                self.renderer.request('/reset', {
                    'env_id': self.env_id,
                    'track_glb_path': result['info']['track_glb_path'],
                    'width': self.size, 'height': self.size, 'fov': 90})
            else:
                result = self.bridge.request('step', action=control.tolist())
            image = self.renderer.frame(self.env_id, result['state'], self.size)
        self.state, self.info = result['state'], result['info']
        terminated = bool(result['terminated']) and not reset
        truncated = bool(result['truncated']) or self.elapsed >= self.max_steps
        self.done = terminated or truncated
        self.info = {**self.info, 'backend': self.backend, 'mode': self.mode,
                     'reset_index': self.episode, 'reset_seed': self.reset_seed,
                     'reset_seed_method': RESET_SEED_METHOD if self.random_start else 'fixed_start_sequential_v1',
                     'adapter_time_limit': truncated and not result['truncated']}
        obs = {
            'image': image,
            'proprio': np.array([self.state['speed_mps'], self.state['yaw_rate']],
                                dtype=np.float32),
            'reward': np.float32(0 if reset else result['reward']),
            'is_first': np.bool_(reset),
            'is_last': np.bool_(self.done),
            'is_terminal': np.bool_(terminated),
        }
        if any(not np.isfinite(value).all() for value in obs.values()):
            raise ValueError('Non-finite simulator observation')
        return obs

    def _mock(self, reset, action):
        # Synthetic unit-test fixture. This is not a driving simulator.
        if reset:
            self.mock_speed, self.mock_yaw, self.mock_x = 0., 0., 0.
        else:
            self.mock_speed = max(0., self.mock_speed + float(action[1]) * .1)
            self.mock_yaw = float(action[0])
            self.mock_x += self.mock_yaw
        grid = np.indices((self.size, self.size))
        image = np.zeros((self.size, self.size, 3), np.uint8)
        image[..., 0] = (grid[1] * 3 + self.elapsed) % 256
        image[..., 1] = (grid[0] * 3 + int(self.mock_x * 3)) % 256
        image[..., 2] = min(255, int(self.mock_speed * 20))
        return {
            'state': {'step_id': self.elapsed, 'tick': self.elapsed * 20,
                'sim_time': self.elapsed * .04, 'speed_mps': self.mock_speed,
                'yaw_rate': self.mock_yaw},
            'reward': self.mock_speed * .04, 'terminated': False,
            'truncated': False,
            'info': {'track_id': self.track_id, 'lap_count': 0,
                     'valid_progress_m': 0, 'synthetic': True}}, image

    def close(self):
        try:
            if self.renderer:
                try:
                    self.renderer.request('/close', {'env_id': self.env_id})
                finally:
                    self.renderer.close()
                    self.renderer = None
        finally:
            if self.bridge:
                self.bridge.close()
                self.bridge = None
