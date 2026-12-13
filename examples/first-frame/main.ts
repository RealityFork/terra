import { startFirstFrame } from '../../docs/agent/code/first-frame';

const canvas = document.querySelector('canvas')!;
const status = document.querySelector<HTMLOutputElement>('#status')!;
const fileInput = document.querySelector<HTMLInputElement>('#asset')!;
let session: Awaited<ReturnType<typeof startFirstFrame>> | undefined;
let queue = Promise.resolve();
let requested = 0;

function show(state: string, message: string) {
  status.dataset.state = state;
  status.textContent = message;
}

function change(scene: 'cube' | 'glb' | 'stopped', file?: File) {
  const request = ++requested;
  show('loading', 'Loading…');
  queue = queue.then(async () => {
    await session?.dispose();
    session = undefined;
    if (request !== requested) return;
    if (scene === 'stopped') {
      show(scene, 'Stopped');
      return;
    }
    const asset = file && URL.createObjectURL(file);
    try {
      session = await startFirstFrame(canvas, { asset, onError(error) {
        if (request === requested) show('error', String(error));
      } });
      if (request === requested) show(scene, file?.name ?? 'Procedural cube');
    } finally {
      if (asset) URL.revokeObjectURL(asset);
    }
  }).catch(error => {
    if (request === requested) show('error', String(error));
  });
}

document.querySelector('#restart')!.addEventListener('click', () => change('cube'));
document.querySelector('#stop')!.addEventListener('click', () => change('stopped'));
fileInput.addEventListener('change', () => {
  const file = fileInput.files?.[0];
  fileInput.value = '';
  if (file) change('glb', file);
});
change('cube');
