"""Label observed pixels and genuine model predictions without inventing frames."""
from pathlib import Path
import av
import numpy as np
from PIL import Image, ImageDraw


def encode_video(path, frames, fps=25):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), 'w') as container:
        stream = None
        for array in frames:
            array = np.asarray(array, np.uint8)
            if stream is None:
                stream = container.add_stream('libx264', rate=fps)
                stream.width, stream.height = array.shape[1], array.shape[0]
                stream.pix_fmt = 'yuv420p'
                stream.options = {'crf': '18'}
            frame = av.VideoFrame.from_ndarray(array, format='rgb24')
            for packet in stream.encode(frame):
                container.mux(packet)
        if stream is None:
            raise ValueError('Cannot encode an empty video')
        for packet in stream.encode():
            container.mux(packet)


def observed_frames(images, caption):
    for index, image in enumerate(images):
        out = Image.new('RGB', (512, 560), '#111827')
        out.paste(Image.fromarray(image).resize((512, 512), Image.Resampling.NEAREST), (0, 48))
        draw = ImageDraw.Draw(out)
        draw.text((12, 8), caption, fill='white')
        draw.text((12, 27), f'Actual {image.shape[1]}x{image.shape[0]} sensor | t={index / 25:.2f}s', fill='white')
        yield np.asarray(out)


def prediction_frames(grid, size, length):
    # Upstream report: batch columns; true/pred/error rows; 2px colored border.
    # Use the first sequence only. The other batch entries repeat the same window.
    for index, image in enumerate(grid[:length]):
        actual = image[2:2 + size, 2:2 + size]
        prediction = image[2 + size:2 + size * 2, 2:2 + size]
        out = Image.new('RGB', (1024, 576), '#111827')
        out.paste(Image.fromarray(actual).resize((512, 512), Image.Resampling.NEAREST), (0, 64))
        out.paste(Image.fromarray(prediction).resize((512, 512), Image.Resampling.NEAREST), (512, 64))
        draw = ImageDraw.Draw(out)
        phase = 'Observed warm-up: reconstruction' if index < length // 2 else 'Open-loop prediction: no new images'
        draw.text((12, 8), 'ACTUAL SIMULATOR SENSOR', fill='white')
        draw.text((524, 8), 'DREAMER WORLD MODEL', fill='white')
        draw.text((12, 30), f'{phase} | same recorded actions | {size}x{size} native pixels', fill='white')
        draw.text((12, 47), f'Window t={index / 25:.2f}s | model future starts at {length / 2 / 25:.2f}s', fill='white')
        yield np.asarray(out)

