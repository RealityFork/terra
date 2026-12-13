import { checkClearcoat, checkDirectLighting, checkSheen } from './lighting/parity.ts';

const status = document.querySelector<HTMLElement>('#status')!;

async function run() {
  const adapter = await navigator.gpu?.requestAdapter();
  if (!adapter) throw new Error('No WebGPU adapter available for the Terra lighting checks.');
  const device = await adapter.requestDevice();
  const report: string[] = [];
  try {
    for (const check of [checkDirectLighting, checkClearcoat, checkSheen]) {
      const completed = await check(device);
      report.push(...completed);
    }
    status.textContent = ['PASS · ' + report.length + ' lighting cases', ...report].join('\n');
    status.dataset.state = 'pass';
  } finally {
    device.destroy();
  }
}

void run().catch(error => {
  status.textContent = error instanceof Error ? error.stack ?? error.message : String(error);
  status.dataset.state = 'fail';
});
