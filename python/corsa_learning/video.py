"""Label observed pixels and genuine model predictions without inventing frames."""
from pathlib import Path
import av
import numpy as np
from PIL import Image, ImageDraw, ImageFont

LABEL_FONT = ImageFont.load_default(size=18)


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
        draw.text((12, 5), caption, fill='white', font=LABEL_FONT)
        draw.text((12, 27), f'Actual {image.shape[1]}x{image.shape[0]} sensor | t={index / 25:.2f}s', fill='white', font=LABEL_FONT)
        yield np.asarray(out)


def prediction_frames(grid, size, length, first_observation_step=0):
    # Upstream report: batch columns; true/pred/error rows; 2px colored border.
    # Use the first sequence only. The other batch entries repeat the same window.
    for index, image in enumerate(grid[:length]):
        actual = image[2:2 + size, 2:2 + size]
        prediction = image[2 + size:2 + size * 2, 2:2 + size]
        out = Image.new('RGB', (1024, 600), '#111827')
        out.paste(Image.fromarray(actual).resize((512, 512), Image.Resampling.NEAREST), (0, 88))
        out.paste(Image.fromarray(prediction).resize((512, 512), Image.Resampling.NEAREST), (512, 88))
        draw = ImageDraw.Draw(out)
        phase = 'Observed warm-up: reconstruction' if index < length // 2 else 'Open-loop prediction: no new images'
        draw.text((12, 6), 'ACTUAL SIMULATOR SENSOR', fill='white', font=LABEL_FONT)
        draw.text((524, 6), 'DREAMER WORLD MODEL', fill='white', font=LABEL_FONT)
        draw.text((12, 32), phase, fill='white', font=LABEL_FONT)
        draw.text((524, 32), f'Same recorded actions | {size}x{size} native pixels', fill='white', font=LABEL_FONT)
        actual_step = first_observation_step + index
        future_step = first_observation_step + length // 2
        draw.text((12, 58), f'Episode t={actual_step / 25:.2f}s (step {actual_step}) | future starts at {future_step / 25:.2f}s', fill='white', font=LABEL_FONT)
        yield np.asarray(out)

