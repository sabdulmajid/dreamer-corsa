"""Build one portable HTML page. Run from this checkout with Python 3.11+."""
import argparse
from base64 import b64encode
from pathlib import Path
import json
import re


def export(dest):
    base = Path(__file__).resolve().parent
    html = (base / "index.html").read_text(encoding="utf-8")
    match = re.search(r'<script id="race-data" type="application/json">(.*?)</script>', html)
    if not match or not (results := json.loads(match[1])) or len(results['schedules']) != 11:
        raise ValueError("Run refresh.py against the verified experiment first")
    posters = ["rise-finish.png", "turn-13.png", "layouts.png"]
    if results['film']:
        posters.append('camera-faults.png')
    for name in posters:
        path = base / "media" / name
        relative = path.relative_to(base).as_posix()
        if html.count(relative) != 1:
            raise ValueError(f"Expected one reference to {relative}")
        uri = "data:image/png;base64," + b64encode(path.read_bytes()).decode("ascii")
        html = html.replace(relative, uri)
    html = html.replace('href="early-pilot.html">Early experiments<',
                        'href="https://github.com/sabdulmajid/dreamer-corsa/blob/gh-pages/early-pilot.html">'
                        'Early viewer source<')
    if "media/" in html or html.count("data:image/png;base64,") != len(posters):
        raise ValueError("Poster and circuit assets are incomplete")
    with dest.open("x", encoding="utf-8") as output:
        output.write(html)
    print(f"Wrote {dest.name}. Recordings and external links require an internet connection.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New HTML file. Existing files are never overwritten.")
    export(parser.parse_args().output)
