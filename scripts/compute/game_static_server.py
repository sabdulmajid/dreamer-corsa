"""Serve the original Next static export on loopback, including extensionless routes."""
import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
import urllib.request


class GameExportHandler(SimpleHTTPRequestHandler):
    def translate_path(self, path):
        file = Path(super().translate_path(path))
        # Next can export both play.html and a play/ route-data directory.
        # The authored page must win over the directory listing in that case.
        if not file.suffix and file.with_suffix('.html').is_file():
            return str(file.with_suffix('.html'))
        return str(file)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--port', type=int, default=3015)
    parser.add_argument('--check', action='store_true', help='Check exported routes/assets, then stop')
    args = parser.parse_args()
    root = args.directory.resolve()
    if not (root / 'play.html').is_file() or not (root / 'index.html').is_file():
        parser.error('Expected original Next export with index.html and play.html')
    server = ThreadingHTTPServer(('127.0.0.1', 0 if args.check else args.port),
        partial(GameExportHandler, directory=str(root)))
    if args.check:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        paths = ['/play?research=1', '/cars/f12026/model/f12026.glb',
            '/tracks/rwanda_official/rwanda_official.glb']
        checked = []
        try:
            for path in paths:
                with urllib.request.urlopen(f'http://127.0.0.1:{server.server_port}{path}', timeout=10) as response:
                    body = response.read()
                    if response.status != 200 or (path.endswith('.glb') and body[:4] != b'glTF'):
                        raise RuntimeError(f'Original exported route or asset failed: {path}')
                    if path.startswith('/play') and 'text/html' not in response.headers['Content-Type']:
                        raise RuntimeError('The /play route did not resolve to exported HTML')
                    if path.startswith('/play') and body != (root / 'play.html').read_bytes():
                        raise RuntimeError('The /play route did not serve the exact authored page')
                    checked.append({'path': path, 'status': response.status,
                        'content_length': int(response.headers['Content-Length'])})
            print(json.dumps({'status': 'passed', 'kind': 'static_export_http_routes', 'checks': checked}))
        finally:
            server.shutdown()
            server.server_close()
        return
    print(json.dumps({'type': 'ready', 'port': server.server_port, 'kind': 'original_static_export'}), flush=True)
    try:
        server.serve_forever()
    finally:
        server.server_close()


if __name__ == '__main__':
    main()
