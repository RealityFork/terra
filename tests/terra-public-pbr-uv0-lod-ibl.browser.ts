import { createTerraStaticGlbRenderer, type TerraStaticGlbRenderer } from '../src/terra/renderer/static/static-glb-renderer.ts';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import { buildPbrUv0LodFixtureGlb } from './terra-pbr-uv0-lod-fixture.ts';
import { settleLongBenchmarkCleanup } from './terra-public-gpu-lod-1080p-cleanup.ts';

const canvas = document.querySelector<HTMLCanvasElement>('#canvas')!;
const output = document.querySelector<HTMLPreElement>('#result')!;
const button = document.querySelector<HTMLButtonElement>('#run')!;
const aoPng = 'iVBORw0KGgoAAAANSUhEUgAAAAIAAAABCAYAAAD0In+KAAAAEUlEQVR4nGNkYGD4/5+BgQEACQkCAPNTu5AAAAAASUVORK5CYII=';

/** Same geometry and normal material; change only AO strength or UV offset. */
function makeScene(control: 'transformed' | 'identity' | 'strength-zero'): Uint8Array {
  const source = parseGLB(buildPbrUv0LodFixtureGlb());
  if (!source.bin) throw new Error('Missing fixture BIN');
  const doc = structuredClone(source.json) as Record<string, any>;
  doc.nodes[0].translation = [-6, 0, -7];
  doc.nodes[1].translation = [6, 0, -60];
  const bytes = Uint8Array.from(atob(aoPng), c => c.charCodeAt(0));
  const aligned = Math.ceil(source.bin.length / 4) * 4;
  const binary = new Uint8Array(Math.ceil((aligned + bytes.length) / 4) * 4);
  binary.set(source.bin); binary.set(bytes, aligned);
  doc.bufferViews.push({ buffer: 0, byteOffset: aligned, byteLength: bytes.length });
  doc.images[0] = { bufferView: doc.bufferViews.length - 1, mimeType: 'image/png' };
  doc.samplers = [{ magFilter: 9728, minFilter: 9728, wrapS: 10497, wrapT: 10497 }];
  doc.textures[0].sampler = 0;
  // glTF defaults metallicFactor to 1, which would remove diffuse IBL entirely.
  doc.materials[0].pbrMetallicRoughness.metallicFactor = 0;
  doc.materials[0].pbrMetallicRoughness.roughnessFactor = 1;
  doc.materials[0].occlusionTexture = {
    index: 0, texCoord: 0, strength: control === 'strength-zero' ? 0 : 1,
    extensions: { KHR_texture_transform: { offset: [control === 'transformed' ? 0.5 : 0, 0], scale: [1, 1] } },
  };
  doc.buffers[0].byteLength = binary.byteLength;
  const json = new TextEncoder().encode(JSON.stringify(doc)), padded = Math.ceil(json.length / 4) * 4;
  const result = new Uint8Array(28 + padded + binary.length), view = new DataView(result.buffer);
  view.setUint32(0, 0x46546c67, true); view.setUint32(4, 2, true); view.setUint32(8, result.length, true);
  view.setUint32(12, padded, true); view.setUint32(16, 0x4e4f534a, true);
  result.fill(32, 20, 20 + padded); result.set(json, 20);
  view.setUint32(20 + padded, binary.length, true); view.setUint32(24 + padded, 0x004e4942, true);
  result.set(binary, 28 + padded);
  return result;
}
async function capture(): Promise<Uint8ClampedArray> {
  const blob = await new Promise<Blob>((resolve, reject) => canvas.toBlob(value =>
    value && value.size ? resolve(value) : reject(new Error('Canvas capture unavailable')), 'image/png'));
  const bitmap = await createImageBitmap(blob);
  try {
    if (bitmap.width !== canvas.width || bitmap.height !== canvas.height || !bitmap.width || !bitmap.height) throw new Error('Invalid capture size');
    const scratch = document.createElement('canvas'); scratch.width = bitmap.width; scratch.height = bitmap.height;
    const context = scratch.getContext('2d', { willReadFrequently: true });
    if (!context) throw new Error('Canvas readback unavailable');
    context.drawImage(bitmap, 0, 0);
    return context.getImageData(0, 0, bitmap.width, bitmap.height).data;
  } finally { bitmap.close(); }
}
function compare(a: Uint8ClampedArray, b: Uint8ClampedArray) {
  if (!a.length || a.length !== b.length) throw new Error('Mismatched captures');
  let changedPixels = 0, maxRgb = 0;
  for (let i = 0; i < a.length; i += 4) {
    let changed = false;
    for (let c = 0; c < 3; c++) { const delta = Math.abs(a[i+c]! - b[i+c]!); maxRgb = Math.max(maxRgb, delta); if (delta > 2) changed = true; }
    if (changed) changedPixels++;
  }
  return { changedPixels, maxRgb };
}
button.addEventListener('click', () => {
  button.disabled = true; output.dataset.state = 'running'; output.textContent = 'RUNNING';
  void (async () => {
    const renderers: TerraStaticGlbRenderer[] = [], errors: string[] = [];
    const operations = new Set<Promise<unknown>>(), retirements: Array<() => Promise<unknown>> = [];
    let status = 'fail', message = '', cleanupPending = false;
    const deadline = performance.now() + 90_000;
    const wait = async <T>(start: () => Promise<T>, label: string, ms = deadline - performance.now()): Promise<T> => {
      if (ms <= 0) throw new Error(label + ' deadline expired');
      const operation = start(); operations.add(operation);
      void operation.then(() => operations.delete(operation), () => operations.delete(operation));
      let timer = 0;
      try { return await Promise.race([operation, new Promise<never>((_, reject) => { timer = window.setTimeout(() => reject(new Error(label + ' timed out')), ms); })]); }
      finally { clearTimeout(timer); }
    };
    try {
      if (!navigator.gpu) { status = 'skip'; message = 'WebGPU unavailable'; return; }
      if (!await wait(() => navigator.gpu.requestAdapter(), 'adapter')) { status = 'skip'; message = 'No WebGPU adapter'; return; }
      const near = 0.1, far = 1000, f = 1 / Math.tan(0.5);
      const projection = new Float32Array([f,0,0,0,0,f,0,0,0,0,far/(near-far),-1,0,0,near*far/(near-far),0]);
      const identity = new Float32Array([1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]);
      const sh = new Float32Array(27); sh[0] = sh[1] = sh[2] = 2 * Math.sqrt(Math.PI) * 0.4;
      const captures: Uint8ClampedArray[][] = [], summaries: Array<{ triangles: number; levels: readonly number[] }> = [];
      const controls = ['transformed', 'identity', 'strength-zero'] as const;
      for (const compact of [false, true]) {
        const opening = createTerraStaticGlbRenderer(canvas, {
          gpuLod: true, textureTransform: 'pbr-uv0', ...(compact ? { gpuLodCompaction: true as const } : {}),
        });
        let renderer: TerraStaticGlbRenderer;
        try { renderer = await wait(() => opening, 'renderer setup'); }
        catch (error) { retirements.push(() => opening.then(async late => { await late.dispose(); late.device.destroy(); }, () => undefined)); throw error; }
        renderers.push(renderer);
        renderer.device.addEventListener('uncapturederror', event => errors.push(event.error.message));
        void renderer.device.lost.then(info => { if (info.reason !== 'destroyed') errors.push('device lost: ' + info.message); });
        await wait(() => renderer.setDiffuseEnvironmentSH(sh), 'diffuse SH update');
        const modeCaptures: Uint8ClampedArray[] = [];
        for (const control of controls) {
          await wait(() => renderer.setScene(makeScene(control)), 'scene setup');
          if (renderer.activeDrawCount !== 4) throw new Error('Expected two primitives × two instances');
          let sample: typeof renderer.gpuLodDiagnostics = null;
          for (let frame = 1; frame <= 120 && !sample; frame++) {
            const result = await wait(() => renderer.renderWithGpuLod({
              viewFromWorld: identity, projectionFromView: projection, cameraPosition: [0,0,0],
              timestampSeconds: frame/60, verticalFovRadians: 1, nearPlane: near, pixelTolerance: 2000,
            }), 'LOD frame');
            if (result.mode !== 'gpu-indirect' || result.occluderDepthMode !== 'disabled' ||
                (compact ? result.compacted !== true : result.compacted !== undefined)) throw new Error('Unexpected LOD mode: ' + JSON.stringify(result));
            await wait(() => renderer.device.queue.onSubmittedWorkDone(), 'LOD fence');
            await wait(() => new Promise<void>(resolve => setTimeout(resolve, 0)), 'readback delivery');
            sample = renderer.gpuLodDiagnostics?.state === 'available' ? renderer.gpuLodDiagnostics : null;
          }
          if (!sample || sample.state !== 'available' || sample.visibleInstanceCount !== 4 ||
              !sample.visibleInstancesByLevel?.[0] || !sample.visibleInstancesByLevel.slice(1).some(value => value > 0) ||
              !sample.submittedTriangleInstances) throw new Error('Missing source/reduced indirect draws: ' + JSON.stringify(sample));
          summaries.push({ triangles: sample.submittedTriangleInstances, levels: sample.visibleInstancesByLevel });
          modeCaptures.push(await wait(capture, 'capture'));
        }
        captures.push(modeCaptures);
        await wait(() => renderer.dispose(), 'release canvas for next mode');
      }
      if (summaries.some(s => s.triangles !== summaries[0]!.triangles || JSON.stringify(s.levels) !== JSON.stringify(summaries[0]!.levels))) throw new Error('Indirect counts differ: ' + JSON.stringify(summaries));
      const parity = controls.map((control, i) => ({ control, ...compare(captures[0]![i]!, captures[1]![i]!) }));
      if (parity.some(item => item.changedPixels)) throw new Error('Legacy/compact pixel mismatch: ' + JSON.stringify(parity));
      const uvControl = compare(captures[0]![0]!, captures[0]![1]!);
      // The identity variant samples the dark texel; hold its UV transform fixed
      // while changing only strength to zero.
      const strengthControl = compare(captures[0]![1]!, captures[0]![2]!);
      if (uvControl.changedPixels < 10 || strengthControl.changedPixels < 10) throw new Error('AO transform or strength control has no measurable effect: ' + JSON.stringify({ uvControl, strengthControl }));
      const farRoi = (image: Uint8ClampedArray) => {
        const background = (canvas.width - 1) * 4; let count = 0;
        for (let y = Math.floor(canvas.height * 0.43); y < Math.floor(canvas.height * 0.57); y++)
          for (let x = Math.floor(canvas.width * 0.52); x < Math.floor(canvas.width * 0.68); x++) {
            const at = (y * canvas.width + x) * 4;
            if ([0,1,2].some(c => Math.abs(image[at+c]! - image[background+c]!) > 2)) count++;
          }
        return count;
      };
      if (captures.some(mode => mode.some(image => farRoi(image) < 4))) throw new Error('Mirrored far instance was not visible in every capture');
      await wait(() => new Promise<void>(resolve => setTimeout(resolve, 0)), 'GPU diagnostics');
      if (errors.length) throw new Error(errors.join(' | '));
      status = 'pass'; message = 'Public diffuse IBL + AO UV0 LOD: legacy/compact counts and pixels agree.\n' +
        JSON.stringify({ summaries, parity, uvControl, strengthControl, capture: 'canvas PNG after queue completion; not GPU texture readback' }, null, 2);
    } catch (error) {
      status = 'fail'; message = String(error instanceof Error ? error.stack ?? error.message : error) + (errors.length ? '\nGPU diagnostics: ' + errors.join(' | ') : '');
    } finally {
      for (const renderer of renderers) retirements.push(() => renderer.dispose());
      const cleanup = settleLongBenchmarkCleanup([...operations], retirements, () => { for (const renderer of renderers) renderer.device.destroy(); });
      let timedOut = false;
      try { await wait(() => cleanup, 'cleanup', 5000); }
      catch (error) { cleanupPending = true; timedOut = /timed out/.test(String(error)); status = 'fail'; message += '\nCleanup pending or failed: ' + String(error); }
      const publish = () => { output.dataset.state = status; output.textContent = status.toUpperCase() + ': ' + message; };
      publish(); button.disabled = cleanupPending;
      if (timedOut) void cleanup.then(() => { message += '\nLate cleanup completed; devices released.'; publish(); button.disabled = false; },
        error => { message += '\nLate cleanup failed: ' + String(error); publish(); });
    }
  })();
});
