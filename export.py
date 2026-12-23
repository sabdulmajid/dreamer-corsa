"""Build one portable HTML page. Run from this checkout with Python 3.11+."""
import argparse
from base64 import b64encode
from pathlib import Path


def export(dest):
    base = Path(__file__).resolve().parent
    html = (base / "index.html").read_text(encoding="utf-8")
    for path in sorted((base / "media").glob("*.png")):
        relative = path.relative_to(base).as_posix()
        if html.count(relative) != 1:
            raise ValueError(f"Expected one reference to {relative}")
        uri = "data:image/png;base64," + b64encode(path.read_bytes()).decode("ascii")
        html = html.replace(relative, uri)
    html = html.replace('href="early-pilot.html"',
                        'href="https://github.com/sabdulmajid/dreamer-corsa/blob/gh-pages/early-pilot.html"')
    if "media/" in html or html.count("data:image/png;base64,") != 3:
        raise ValueError("Poster and circuit assets are incomplete")
    with dest.open("x", encoding="utf-8") as output:
        output.write(html)
    print(f"Wrote {dest.name}. Recordings and external links require an internet connection.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New HTML file. Existing files are never overwritten.")
    export(parser.parse_args().output)
