"""Check the public previews and cuts without the private episode archive."""
from PIL import Image

from corsa_env import ROOT
from scripts.showcase.highlights import BLOCK, CUTS, FPS, RATE
from scripts.showcase.visual import original
from scripts.showcase.visual_previews import BRAKING, DELAY_MS, HAIRPIN


def test_preview_clocks_and_marker_samples():
    for name, offsets in [('south-hairpin',HAIRPIN),('record-lap',BRAKING)]:
        with Image.open(ROOT/f'docs/media/{name}.gif') as gif:
            assert gif.n_frames == len(offsets) and gif.info['loop'] == 0
            for i in range(gif.n_frames):
                gif.seek(i)
                assert gif.info['duration'] == DELAY_MS == offsets.step*1000//FPS
    runs = original('corner')[1]['runs']
    for key in ('A','C'):
        run = runs[key]
        assert run['stations']['3400']['frame'] - run['start']['frame'] in HAIRPIN
    final = runs['C']['final_frame'] - runs['C']['start']['frame']
    assert HAIRPIN[0] < final < HAIRPIN[-1]
    assert 1152 in BRAKING and 1152 + 3*FPS in BRAKING


def test_film_preserves_source_durations():
    _, corner, forecast, training = CUTS
    assert (corner.start,corner.end) == (0,original('corner')[1]['frames'])
    assert forecast.length == 256 and forecast.repeat == 2
    for source in original('generated-d')[1]['sources']:
        assert source['outcome'] == 'collision'
        assert training.start < source['source_frames'] < training.end
    for cut in CUTS:
        first,end = cut.samples
        assert end - first == cut.length*BLOCK == cut.length*RATE//FPS
