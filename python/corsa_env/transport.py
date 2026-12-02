"""Bounded local process and HTTP transports. Simulator output is authoritative."""
import base64
import json
import os
import queue
import subprocess
import threading
import urllib.request
from pathlib import Path


class JsonProcess:
    def __init__(self, command, cwd, timeout=60, env=None):
        self.timeout = timeout
        self.sequence = 0
        self.lines = queue.Queue()
        self.process = subprocess.Popen(
            command, cwd=cwd, env={**os.environ, **(env or {})},
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
            bufsize=1)  # Child diagnostics inherit stderr, never the JSON pipe.
        def read():
            for line in self.process.stdout:
                self.lines.put(line)
            self.lines.put(None)
        self.thread = threading.Thread(target=read, daemon=True)
        self.thread.start()

    def receive(self):
        try:
            line = self.lines.get(timeout=self.timeout)
        except queue.Empty as exc:
            self.close()
            raise TimeoutError('Simulator or renderer response timed out') from exc
        if line is None:
            raise RuntimeError(f'Child process exited ({self.process.poll()})')
        try:
            return json.loads(line)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f'Non-JSON child stdout: {line[:200]}') from exc

    def request(self, method, **params):
        self.sequence += 1
        self.process.stdin.write(json.dumps(
            {'id': self.sequence, 'method': method, 'params': params},
            allow_nan=False) + '\n')
        self.process.stdin.flush()
        result = self.receive()
        if result.get('id') != self.sequence or not result.get('ok'):
            raise RuntimeError(f'Bridge request failed: {result}')
        return result

    def close(self):
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=5)
        for pipe in (self.process.stdin, self.process.stdout):
            if pipe:
                pipe.close()


def node_binary(root):
    candidate = Path(root) / 'node_modules/node/bin/node'
    return str(candidate) if candidate.exists() else 'node'


class Renderer:
    def __init__(self, root, url=None, timeout=120):
        self.child = None
        self.timeout = timeout
        if url is None:
            self.child = JsonProcess([
                node_binary(root), 'packages/sensor-renderer/server.mjs',
                '--port', '0', '--asset-root', str(Path(root) / 'assets/tracks')],
                root, timeout=timeout)
            ready = self.child.receive()
            if ready.get('type') != 'ready':
                self.child.close()
                raise RuntimeError(f'Renderer did not become ready: {ready}')
            url = f"http://127.0.0.1:{ready['port']}"
        self.url = url.rstrip('/')

    def request(self, endpoint, payload):
        request = urllib.request.Request(
            self.url + endpoint, json.dumps(payload, allow_nan=False).encode(),
            {'Content-Type': 'application/json'})
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            result = json.load(response)
        if not result.get('ok'):
            raise RuntimeError(f'Renderer request failed: {result}')
        return result

    def frame(self, env_id, state, size):
        import numpy as np
        result = self.request('/render', {
            'env_id': env_id, 'state': state, 'format': 'rgb'})
        for field in ('tick', 'step_id'):
            if result.get(field) != state[field]:
                raise RuntimeError(f'Stale rendered frame: {field}')
        if (result.get('width'), result.get('height'), result.get('channels'),
                result.get('dtype')) != (size, size, 3, 'uint8'):
            raise ValueError('Renderer returned an invalid image format')
        raw = base64.b64decode(result['rgb_base64'], validate=True)
        if len(raw) != size * size * 3:
            raise ValueError('Renderer returned an invalid image length')
        return np.frombuffer(raw, np.uint8).reshape(size, size, 3).copy()

    def close(self):
        if self.child:
            self.child.close()

