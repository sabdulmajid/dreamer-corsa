/** JSON-lines bridge. Standard output is reserved for exactly one reply per request. */
import { createInterface } from 'node:readline';
import { format } from 'node:util';

console.log = (...args: unknown[]) => process.stderr.write(format(...args) + '\n');
const { Episode } = await import('./episode.ts');
const episode = new Episode();
const input = createInterface({ input: process.stdin, crlfDelay: Infinity });
let lastId = -1;
let lastRequest = '';
let lastReply = '';

for await (const line of input) {
  if (!line.trim()) continue;
  let request: { id?: number; method?: string; params?: Record<string, unknown> } = {};
  let close = false;
  let response: unknown;
  try {
    if (Buffer.byteLength(line) > 65536) throw new Error('request exceeds 64 KiB');
    const parsed: unknown = JSON.parse(line);
    if (parsed === null || typeof parsed !== 'object' || Array.isArray(parsed)) throw new Error('request must be an object');
    request = parsed;
    if (!Number.isSafeInteger(request.id) || request.id! < 0) throw new Error('id must be a non-negative safe integer');
    if (request.id === lastId) {
      if (line !== lastRequest) throw new Error('request id reused with different content');
      process.stdout.write(lastReply + '\n');
      continue;
    }
    if (request.id! < lastId) throw new Error('stale request id');
    if (request.params !== undefined && (request.params === null || typeof request.params !== 'object' || Array.isArray(request.params))) {
      throw new Error('params must be an object');
    }
    const params = request.params ?? {};
    if (request.method === 'reset') response = { id: request.id, ok: true, ...episode.reset(params) };
    else if (request.method === 'step') response = { id: request.id, ok: true, ...episode.step(params.action) };
    else if (request.method === 'close') {
      response = { id: request.id, ok: true, closed: true };
      close = true;
    } else throw new Error(`unknown method: ${request.method}`);
  } catch (error) {
    response = { id: request.id ?? null, ok: false, error: { code: 'INVALID_REQUEST', message: error instanceof Error ? error.message : String(error) } };
  }
  const reply = JSON.stringify(response);
  if ((response as { ok: boolean }).ok) {
    lastId = request.id!;
    lastRequest = line;
    lastReply = reply;
  }
  process.stdout.write(reply + '\n');
  if (close) {
    input.close();
    process.stdin.destroy();
    break;
  }
}
