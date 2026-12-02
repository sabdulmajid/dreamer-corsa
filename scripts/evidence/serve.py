"""Serve recorded evidence on loopback, including byte ranges for video seeking."""
import argparse
import re
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


class EvidenceHandler(SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header('Accept-Ranges', 'bytes')
        super().end_headers()

    def send_head(self):
        self.byte_range = None
        file = Path(self.translate_path(self.path))
        requested = self.headers.get('Range')
        if requested is None or not file.is_file():
            return super().send_head()
        size = file.stat().st_size
        match = re.fullmatch(r'bytes=(\d*)-(\d*)', requested.strip())
        if match and any(match.groups()) and size:
            left, right = match.groups()
            if left:
                start, end = int(left), min(int(right) if right else size - 1, size - 1)
            else:
                start, end = max(0, size - int(right)), size - 1
            valid = 0 <= start <= end < size
        else:
            valid = False
        if not valid:
            self.send_response(416)
            self.send_header('Content-Range', f'bytes */{size}')
            self.send_header('Content-Length', '0')
            self.end_headers()
            return None
        stream = file.open('rb')
        stream.seek(start)
        self.byte_range = (start, end)
        self.send_response(206)
        self.send_header('Content-Type', self.guess_type(str(file)))
        self.send_header('Content-Length', str(end - start + 1))
        self.send_header('Content-Range', f'bytes {start}-{end}/{size}')
        self.send_header('Last-Modified', self.date_time_string(file.stat().st_mtime))
        self.end_headers()
        return stream

    def copyfile(self, source, outputfile):
        if self.byte_range is None:
            return super().copyfile(source, outputfile)
        remaining = self.byte_range[1] - self.byte_range[0] + 1
        try:
            while remaining:
                block = source.read(min(65536, remaining))
                if not block:
                    break
                outputfile.write(block)
                remaining -= len(block)
        except (BrokenPipeError, ConnectionResetError):
            pass  # Browsers can cancel a media request when the playhead moves.


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--port', type=int, default=8788)
    args = parser.parse_args()
    directory = args.directory.resolve()
    has_manifest = (directory / 'manifest.json').is_file()
    has_catalog = (directory / 'index.html').is_file() and any(directory.glob('*/manifest.json'))
    if not (has_manifest or has_catalog):
        parser.error('Directory must contain a viewer manifest or an index with packaged viewers')
    server = ThreadingHTTPServer(('127.0.0.1', args.port), partial(EvidenceHandler, directory=str(directory)))
    print(f'Recorded evidence: http://127.0.0.1:{server.server_port}/', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == '__main__':
    main()
