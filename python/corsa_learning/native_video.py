"""Stream original-game canvas frames; hashes refer to lossless source RGB."""
import hashlib
import io
import json
from pathlib import Path
import av
import numpy as np
from PIL import Image


class NativeCanvasRecorder:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.container = av.open(str(self.directory / 'native-canvas.mp4'), 'w')
        self.stream = None
        self.index = (self.directory / 'native-canvas-frames.jsonl').open('w', buffering=1)
        self.frames, self.last_png, self.last_row = 0, None, None
        self.midlap_saved, self.closed = False, False
        self.profile = None

    def add(self, png, state, info, policy_image):
        array = np.asarray(Image.open(io.BytesIO(png)).convert('RGB'), np.uint8)
        if self.stream is None:
            self.stream = self.container.add_stream('libx264', rate=25)
            self.stream.width, self.stream.height = array.shape[1], array.shape[0]
            self.stream.pix_fmt = 'yuv420p'
            self.stream.options = {'crf': '18', 'preset': 'veryfast'}
            self.stream.codec_context.thread_count = 2
            self.profile = {key: info.get(key) for key in ('environment', 'vehicle', 'track_id',
                'camera', 'renderer', 'fidelity')}
            (self.directory / 'native-start.png').write_bytes(png)
        if array.shape != (self.stream.height, self.stream.width, 3):
            raise RuntimeError('Original canvas dimensions changed during recording')
        if state['step_id'] != self.frames or state['tick'] != self.frames * 20:
            raise RuntimeError('Original canvas sequence skipped or duplicated an action frame')
        frame = av.VideoFrame.from_ndarray(array, format='rgb24')
        for packet in self.stream.encode(frame):
            self.container.mux(packet)
        row = {'frame_index': self.frames, 'episode_id': state['episode_id'],
            'step_id': state['step_id'], 'tick': state['tick'], 'sim_time': state['sim_time'],
            'width': array.shape[1], 'height': array.shape[0], 'channels': 3, 'dtype': 'uint8',
            'source_frame_sha256': hashlib.sha256(array.tobytes()).hexdigest(),
            'png_sha256': hashlib.sha256(png).hexdigest(),
            'policy_rgb_sha256': hashlib.sha256(np.asarray(policy_image, np.uint8).tobytes()).hexdigest()}
        self.index.write(json.dumps(row) + '\n')
        if self.frames == 0:
            (self.directory / 'native-start.json').write_text(json.dumps(row, indent=2) + '\n')
        if (not self.midlap_saved and info['valid_progress_m'] >= info['track_length_m'] / 2):
            (self.directory / 'native-midlap.png').write_bytes(png)
            (self.directory / 'native-midlap.json').write_text(json.dumps(row, indent=2) + '\n')
            self.midlap_saved = True
        self.last_png, self.last_row = png, row
        self.frames += 1

    def close(self):
        if self.closed:
            return
        self.closed = True
        try:
            if self.stream is not None:
                for packet in self.stream.encode():
                    self.container.mux(packet)
            self.container.close()
        finally:
            self.index.close()
        if self.last_png is not None:
            (self.directory / 'native-end.png').write_bytes(self.last_png)
            (self.directory / 'native-end.json').write_text(json.dumps(self.last_row, indent=2) + '\n')
        metadata = {'source': 'Original LibreCorsa DriveSession canvas, captured during policy execution',
            'frames': self.frames, 'fps': 25, 'frame_index_matches_step_id': True,
            'frame_hash_encoding': 'source_frame_sha256 hashes uncompressed RGB uint8 row-major source pixels, three bytes per pixel; not PNG bytes or decoded lossy MP4',
            'policy_observation_dimensions': [64, 64, 3],
            'canvas_dimensions': [self.stream.width, self.stream.height, 3] if self.stream else None,
            'profile': self.profile, 'midlap_snapshot_available': self.midlap_saved,
            'presentation_geometry_substitution': False, 'video_codec': 'H264, CRF18, yuv420p'}
        (self.directory / 'native-canvas.json').write_text(json.dumps(metadata, indent=2) + '\n')
