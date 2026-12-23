"""A single 25 Hz clock controls the three panes and all labels."""
from functools import cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

INK, MUTED, LIME, BLUE = '#f6f8f9', '#b6c1cc', '#d3fc54', '#75dbff'
PANEL, BASE, LINE, AMBER, RED = '#151d26', '#0c1015', '#344150', '#ffbd69', '#ff876e'
DRIVERS = {
    'original': ('Original', 'Use each image as received', INK),
    'robust': ('Basic repair', 'Use recent motion and the last clear image', INK),
    'fallback': ('Simple fallback', 'Hold the last clear image and cut throttle', BLUE),
    'memory': ('Memory repair', 'Predict bend and target speed with Dreamer history', LIME),
}
FAULTS = {'black': 'Camera blackout', 'stuck': 'Frozen camera', 'blur': 'Horizontal blur',
          'band': 'Blocked camera rows'}
X = [32, 656, 1280]
Y = 266
SIZE = (1920, 1080)


@cache
def font(size, style):
    mac = Path('/System/Library/Fonts')
    if (mac / 'Avenir Next.ttc').exists():
        if style == 'mono':
            return ImageFont.truetype(str(mac / 'Menlo.ttc'), size)
        return ImageFont.truetype(str(mac / 'Avenir Next.ttc'), size, index=0 if style == 'bold' else 5)
    family = 'DejaVuSans' + {'normal': '', 'bold': '-Bold', 'mono': 'Mono'}[style]
    return ImageFont.truetype(family + '.ttf', size)


class Layout:
    def __init__(self, seed, case, event, start, end, sound):
        self.ev, self.start, self.end = event, start, end
        self.image = Image.new('RGB', SIZE, BASE)
        self.d = ImageDraw.Draw(self.image)
        for x in (32, 48, 64):
            self.d.polygon([(x, 51), (x+10, 51), (x+20, 25), (x+10, 25)], fill=LIME)
        self.text(100, 38, 'DREAMER CORSA', 24, LIME, 'bold')
        self.text(348, 38, f'RISE SHORT   /   FIT {seed}   /   CASE {case:02}', 21, MUTED, 'mono')
        self.text(1888, 38, f'REPLAY   /   1×   /   {DRIVERS[sound][0].upper()} ENGINE AUDIO',
                  21, MUTED, 'mono', 'rm')
        self.text(32, 101, FAULTS[event['kind']], 56, INK, 'bold')
        n = event['steps']
        self.text(1888, 102, f'{n*40} ms   /   {n} frames at 25 Hz', 33, AMBER, 'bold', 'rm')
        self.text(32, 1032, 'Clean onboard views  ·  Recreated 64×64 camera feeds  ·  Recorded control requests',
                  25, MUTED)
        self.text(1888, 1032, 'LibreCorsa   /   LC26', 25, MUTED, 'bold', 'rm')

    def text(self, x, y, msg, size, color=INK, style='normal', align='lm'):
        self.d.text((x, y), msg, fill=color, font=font(size, style), anchor=align)

    def timeline(self, i):
        a = self.ev['start']
        b = a + self.ev['steps']
        if i < a:
            msg, color = f'Fault starts in {(a-i)/25:.2f} s', INK
        elif i < b:
            msg, color = f'Fault active   /   {(b-i)*40} ms left', AMBER
        else:
            msg, color = f'Camera restored   /   {(i-b)/25:.2f} s ago', INK
        self.text(32, 921, msg, 30, color, 'bold')
        self.text(1888, 921, f'{i/25:.2f} s since reset', 24, MUTED, 'mono', 'rm')

        def axis(t):
            return round(40 + 1840 * (t-self.start) / (self.end-self.start))
        self.d.rectangle((40, 962, 1880, 975), fill=LINE)
        self.d.rectangle((axis(a), 962, axis(b)-1, 975), fill=AMBER)
        self.d.rectangle((axis(i)-5, 946, axis(i)+5, 991), fill=INK)

    def command(self, x, y, name, value, steering=False):
        if steering:
            side = ('R' if value > 0 else 'L') if round(abs(value)*100) else ''
            x0, x1, color = x+190, x+190+round(value*190), BLUE
        else:
            side = ''
            x0, x1, color = x, x+round(abs(value)*380), RED if value < 0 else LIME
        self.text(x, y, name, 23)
        self.text(x+380, y, f'{abs(value)*100:.0f}% {side}'.strip(), 23, color, 'mono', 'rm')
        self.d.rectangle((x, y+19, x+380, y+28), fill=LINE)
        if x1 != x0:
            self.d.rectangle((min(x0, x1), y+19, max(x0, x1), y+28), fill=color)
        if steering:
            self.d.rectangle((x+189, y+14, x+191, y+33), fill=INK)

    def pane(self, column, trial, row, clean, sensor):
        x = X[column]
        title, description, color = DRIVERS[trial['arm']]
        self.d.rectangle((x, 156, x+607, 858), fill=PANEL)
        self.d.rectangle((x, 156, x+607, 160), fill=color)
        self.text(x+20, 197, title, 34, color, 'bold')
        self.text(x+20, 239, description, 22, MUTED)
        self.image.paste(clean, (x, Y))
        if sensor is None:
            reason = trial['termination_reason']
            label = 'FINISHED · INVALID LAP' if reason == 'invalid_lap_complete' else reason.replace('_', ' ').upper()
            self.text(x+304, 688, label, 38, LIME if trial['native_valid_lap'] else RED, 'bold', 'mm')
            self.text(x+304, 743, f"Run ended at {trial['actions']/25:.2f} s", 29, INK, 'normal', 'mm')
            held = 'Final frame held'
            if reason == 'invalid_lap_complete' and trial['off_track_s']:
                held += f"  ·  {trial['off_track_s']:.3f} s off track"
            self.text(x+304, 796, held, 24, MUTED, 'normal', 'mm')
            return
        self.text(x+92, 634, '64×64 SENSOR', 19, MUTED, 'mono', 'mm')
        self.image.paste(Image.fromarray(sensor).resize((144, 144), Image.Resampling.NEAREST), (x+20, 657))
        alert = row['bad']
        if alert:
            self.d.rectangle((x+17, 654, x+166, 803), outline=AMBER, width=3)
        self.text(x+92, 829, 'ALERT' if alert else 'NO ALERT', 20, AMBER if alert else MUTED, 'mono', 'mm')
        self.text(x+186, 661, f"{row['state']['speed_mps']*3.6:.0f}", 59, INK, 'bold')
        self.text(x+314, 667, 'km/h', 24, MUTED)
        steer, pedal = row['action']
        self.command(x+190, 729, 'Steering', steer, True)
        self.command(x+190, 803, 'Brake' if pedal < 0 else 'Throttle', pedal)
