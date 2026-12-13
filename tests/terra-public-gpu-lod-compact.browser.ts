import { createTerraStaticGlbRenderer, type TerraStaticGlbRenderer } from '../src/terra/renderer/static/static-glb-renderer.ts';
import { createViewerAttributeAwareLodFixtureGlb } from './support/terra/fixtures/viewer-attribute-aware-lod-fixture.ts';
import { parseGLB } from '../src/terra/gltf/glb.ts';

const output = document.querySelector<HTMLPreElement>('#result')!;
const button = document.querySelector<HTMLButtonElement>('#run')!;
const canvases = [document.querySelector<HTMLCanvasElement>('#legacy')!, document.querySelector<HTMLCanvasElement>('#compact')!];
function sceneBytes(): Uint8Array {
  const source = parseGLB(createViewerAttributeAwareLodFixtureGlb());
  if (!source.bin) throw new Error('Fixture has no BIN');
  const json = structuredClone(source.json) as Record<string, any>;
  json.nodes[0].translation = [-6, 0, -7];
  json.nodes[1].translation = [6, 0, -60];
  json.nodes[1].scale = [-1, 1, 1];
  const encoded = new TextEncoder().encode(JSON.stringify(json));
  const padded = Math.ceil(encoded.length / 4) * 4;
  const bytes = new Uint8Array(28 + padded + source.bin.length);
  const data = new DataView(bytes.buffer);
  data.setUint32(0, 0x46546c67, true); data.setUint32(4, 2, true); data.setUint32(8, bytes.length, true);
  data.setUint32(12, padded, true); data.setUint32(16, 0x4e4f534a, true);
  bytes.fill(0x20, 20, 20 + padded); bytes.set(encoded, 20);
  data.setUint32(20 + padded, source.bin.length, true); data.setUint32(24 + padded, 0x004e4942, true);
  bytes.set(source.bin, 28 + padded);
  return bytes;
}
async function pixels(canvas: HTMLCanvasElement): Promise<Uint8ClampedArray> {
  const blob = await new Promise<Blob>((resolve, reject) =>
    canvas.toBlob(value => value ? resolve(value) : reject(new Error('Canvas capture failed'))));
  const image = await createImageBitmap(blob);
  try {
    const scratch = document.createElement('canvas'); scratch.width = image.width; scratch.height = image.height;
    const context = scratch.getContext('2d');
    if (!context) throw new Error('2D capture context unavailable');
    context.drawImage(image, 0, 0);
    return context.getImageData(0, 0, image.width, image.height).data;
  } finally { image.close(); }
}
button.addEventListener('click', () => {
  button.disabled = true; output.dataset.state = 'running'; output.textContent = 'RUNNING';
  void (async () => {
    const renderers: TerraStaticGlbRenderer[] = [];
    const errors: string[] = [];
    let cleanupPending = false;
    const deadline = performance.now() + 60_000;
    async function bounded<T>(start: () => Promise<T>, label: string): Promise<T> {
      const remaining = deadline - performance.now();
      if (remaining <= 0) throw new Error('Deadline expired before ' + label);
      let timer = 0;
      try {
        return await Promise.race([start(), new Promise<never>((_, reject) => {
          timer = window.setTimeout(() => reject(new Error(label + ' timed out')), remaining);
        })]);
      } finally { clearTimeout(timer); }
    }
    try {
      if (!navigator.gpu) { output.dataset.state = 'skip'; output.textContent = 'SKIP: WebGPU unavailable'; return; }
      if (!await bounded(() => navigator.gpu.requestAdapter(), 'adapter')) {
        output.dataset.state = 'skip'; output.textContent = 'SKIP: no WebGPU adapter'; return;
      }
      const scene = sceneBytes();
      const f = 1 / Math.tan(0.5);
      const projection = new Float32Array([f, 0, 0, 0, 0, f, 0, 0, 0, 0, -1.001001, -1, 0, 0, -0.1001001, 0]);
      const identity = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
      const snapshots = [];
      const captures = [];
      for (let mode = 0; mode < 2; mode++) {
        if (performance.now() >= deadline) throw new Error('Deadline expired before renderer setup');
        const opening = createTerraStaticGlbRenderer(canvases[mode]!, {
          gpuLod: true, ...(mode ? { gpuLodCompaction: true as const } : {}),
        });
        let renderer: TerraStaticGlbRenderer;
        try { renderer = await bounded(() => opening, 'renderer setup'); }
        catch (error) { cleanupPending = true; void opening.then(late => late.dispose()).catch(() => undefined); throw error; }
        renderers.push(renderer);
        renderer.device.addEventListener('uncapturederror', event => errors.push(event.error.message));
        void renderer.device.lost.then(info => errors.push('device lost: ' + info.reason + ' ' + info.message));
        await bounded(() => renderer.setScene(scene), 'scene setup');
        let sample = null as typeof renderer.gpuLodDiagnostics;
        for (let frame = 1; frame <= 120 && !sample; frame++) {
          const result = await bounded(() => renderer.renderWithGpuLod({
            viewFromWorld: identity, projectionFromView: projection, cameraPosition: [0, 0, 0],
            timestampSeconds: frame / 60, verticalFovRadians: 1, nearPlane: 0.1, pixelTolerance: 2000,
          }), 'LOD frame');
          if (result.mode !== 'gpu-indirect' || (mode === 1 && result.compacted !== true) ||
              (mode === 0 && result.compacted !== undefined) || result.occluderDepthMode !== 'disabled') {
            throw new Error('Unexpected render mode: ' + JSON.stringify(result));
          }
          await bounded(() => renderer.device.queue.onSubmittedWorkDone(), 'frame fence');
          await bounded(() => new Promise<void>(resolve => setTimeout(resolve, 0)), 'readback');
          sample = renderer.gpuLodDiagnostics;
        }
        if (!sample || sample.state !== 'available' || sample.visibleInstanceCount !== 2 ||
            !sample.visibleInstancesByLevel?.[0] || !sample.visibleInstancesByLevel.slice(1).some(n => n > 0) ||
            sample.submittedTriangleInstances === null || sample.submittedTriangleInstances <= 0) {
          throw new Error('Expected two nonzero instances in different LODs: ' + JSON.stringify(sample));
        }
        snapshots.push(sample);
        captures.push(await bounded(() => pixels(canvases[mode]!), 'pixel capture'));
      }
      if (snapshots[0]!.submittedTriangleInstances !== snapshots[1]!.submittedTriangleInstances ||
          JSON.stringify(snapshots[0]!.visibleInstancesByLevel) !== JSON.stringify(snapshots[1]!.visibleInstancesByLevel)) {
        throw new Error('Actual indirect readback differs: ' + JSON.stringify(snapshots));
      }
      const left = captures[0]!, right = captures[1]!;
      const width = canvases[0]!.width, height = canvases[0]!.height;
      if (width < 1 || height < 1 || width !== canvases[1]!.width || height !== canvases[1]!.height ||
          left.length !== width * height * 4 || right.length !== left.length) throw new Error('Capture dimensions differ');
      const foreground = (data: Uint8ClampedArray, x0: number, x1: number): number => {
        const background = (width - 1) * 4; // Top-right is outside both objects.
        let count = 0;
        for (let y = Math.floor(height * 0.43); y < Math.floor(height * 0.57); y++) {
          for (let x = Math.floor(width * x0); x < Math.floor(width * x1); x++) {
            const offset = (y * width + x) * 4;
            if ([0, 1, 2].some(channel => Math.abs(data[offset + channel]! - data[background + channel]!) > 2)) count++;
          }
        }
        return count;
      };
      const regions = [left, right].map(data => ({ near: foreground(data, 0.1, 0.4), mirroredFar: foreground(data, 0.52, 0.68) }));
      if (regions.some(region => region.near < 4 || region.mirroredFar < 4)) {
        throw new Error('Missing near or mirrored far foreground: ' + JSON.stringify(regions));
      }
      let maxDelta = 0, changed = 0, varyingPixels = 0;
      for (let i = 0; i < left.length; i += 4) {
        if ([0, 1, 2].some(c => Math.abs(left[i + c]! - left[c]!) > 2)) varyingPixels++;
      }
      if (varyingPixels < 4) throw new Error('Canvas capture lacks visible geometry variation');
      for (let i = 0; i < left.length; i += 4) for (let c = 0; c < 3; c++) {
        const delta = Math.abs(left[i + c]! - right[i + c]!); maxDelta = Math.max(maxDelta, delta);
        if (delta > 2) changed++;
      }
      if (changed !== 0) throw new Error('Pixel mismatch: max delta=' + maxDelta + ', channels >2=' + changed);
      if (errors.length) throw new Error('GPU errors: ' + errors.join(' | '));
      output.dataset.state = 'pass';
      output.textContent = 'PASS: mixed CW/CCW public LOD; GPU indirect readback and RGB captures match\n' +
        JSON.stringify({ snapshots, foregroundPixelsByPath: regions, maxRgbDelta: maxDelta, channelsOverTwo: changed }, null, 2);
    } catch (error) {
      output.dataset.state = 'fail';
      output.textContent = 'FAIL: ' + (error instanceof Error ? error.stack ?? error.message : String(error)) +
        (errors.length ? '\nGPU: ' + errors.join(' | ') : '');
    } finally {
      for (const renderer of renderers) {
        try {
          let timer = 0;
          await Promise.race([renderer.dispose(), new Promise<never>((_, reject) => {
            timer = window.setTimeout(() => reject(new Error('cleanup timeout')), 5000);
          })]).finally(() => clearTimeout(timer));
        } catch (error) { cleanupPending = true; output.dataset.state = 'fail'; output.textContent += '\nCleanup: ' + String(error); }
      }
      button.disabled = cleanupPending;
    }
  })();
});
