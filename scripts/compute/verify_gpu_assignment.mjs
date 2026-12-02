// Cross-check the browser GPU process against the single GPU visible to this job.
// Keep this record private: it contains process IDs and GPU identifiers.
import { execFile } from 'node:child_process';
import { promisify } from 'node:util';
import { writeFile } from 'node:fs/promises';
const run = promisify(execFile);

export async function verifyGpuAssignment(browser, output) {
  const session = await browser.newBrowserCDPSession();
  const { processInfo } = await session.send('SystemInfo.getProcessInfo');
  await session.detach();
  const gpuPids = processInfo.filter(item => /gpu/i.test(item.type)).map(item => item.id);
  const options = { timeout: 10000, maxBuffer: 2_000_000 };
  const { stdout: uuidText } = await run('nvidia-smi', ['--query-gpu=uuid', '--format=csv,noheader'], options);
  const visibleUuids = uuidText.trim().split('\n').map(value => value.trim()).filter(Boolean);
  const { stdout: xml } = await run('nvidia-smi', ['-q', '-x'], options);
  const matches = [];
  for (const gpu of xml.matchAll(/<gpu id="[^"]*">([\s\S]*?)<\/gpu>/g)) {
    const uuid = gpu[1].match(/<uuid>([^<]+)<\/uuid>/)?.[1];
    for (const process of gpu[1].matchAll(/<process_info>([\s\S]*?)<\/process_info>/g)) {
      const pid = Number(process[1].match(/<pid>(\d+)<\/pid>/)?.[1]);
      if (gpuPids.includes(pid)) matches.push({ uuid, pid });
    }
  }
  const verified = visibleUuids.length === 1 && gpuPids.length > 0 && matches.length > 0 &&
    matches.every(item => visibleUuids.includes(item.uuid));
  await writeFile(output, JSON.stringify({ verified, visibleUuids, gpuPids, matches,
    cudaVisibleDevices: process.env.CUDA_VISIBLE_DEVICES ?? null,
    slurmJobGpus: process.env.SLURM_JOB_GPUS ?? null }, null, 2) + '\n');
  if (!verified) throw new Error('Could not match the browser GPU process to the assigned visible GPU');
  return true;
}
