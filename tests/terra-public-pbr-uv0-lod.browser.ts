import { createTerraStaticGlbRenderer, type TerraStaticGlbRenderer } from '../src/terra/renderer/static/static-glb-renderer.ts';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import { buildPbrUv0LodFixtureGlb } from './terra-pbr-uv0-lod-fixture.ts';
import { settleLongBenchmarkCleanup } from './terra-public-gpu-lod-1080p-cleanup.ts';

const canvas = document.querySelector<HTMLCanvasElement>('#canvas')!;
const output = document.querySelector<HTMLPreElement>('#result')!;
const button = document.querySelector<HTMLButtonElement>('#run')!;

function positionedScene(removeTransform = false): Uint8Array {
  const source = parseGLB(buildPbrUv0LodFixtureGlb());
  if (!source.bin) throw new Error('Missing fixture BIN');
  const doc = structuredClone(source.json) as Record<string, any>;
  doc.nodes[0].translation = [-6, 0, -7];
  doc.nodes[1].translation = [6, 0, -60];
  if (removeTransform) {
    delete doc.materials[0].normalTexture.extensions;
    // The original core selector is UV1, overridden to UV0 by the extension.
    // Keep the negative control on that same effective UV0 set.
    doc.materials[0].normalTexture.texCoord = 0;
  }
  const json = new TextEncoder().encode(JSON.stringify(doc));
  const padded = Math.ceil(json.length / 4) * 4;
  const bytes = new Uint8Array(28 + padded + source.bin.length), view = new DataView(bytes.buffer);
  view.setUint32(0, 0x46546c67, true); view.setUint32(4, 2, true); view.setUint32(8, bytes.length, true);
  view.setUint32(12, padded, true); view.setUint32(16, 0x4e4f534a, true);
  bytes.fill(32, 20, 20 + padded); bytes.set(json, 20);
  view.setUint32(20 + padded, source.bin.length, true); view.setUint32(24 + padded, 0x004e4942, true);
  bytes.set(source.bin, 28 + padded);
  return bytes;
}

async function capture(): Promise<Uint8ClampedArray> {
  const blob = await new Promise<Blob>((resolve, reject) => canvas.toBlob(value =>
    value && value.size ? resolve(value) : reject(new Error('Canvas capture unavailable')), 'image/png'));
  const bitmap = await createImageBitmap(blob);
  try {
    if (!bitmap.width || !bitmap.height || bitmap.width !== canvas.width || bitmap.height !== canvas.height) throw new Error('Invalid capture dimensions');
    const scratch = document.createElement('canvas');
    scratch.width = bitmap.width; scratch.height = bitmap.height;
    const context = scratch.getContext('2d', { willReadFrequently: true });
    if (!context) throw new Error('Canvas readback unavailable');
    context.drawImage(bitmap, 0, 0);
    return context.getImageData(0, 0, bitmap.width, bitmap.height).data;
  } finally { bitmap.close(); }
}

button.addEventListener('click', () => {
  button.disabled = true; output.dataset.state = 'running'; output.textContent = 'RUNNING';
  void (async () => {
    const renderers: TerraStaticGlbRenderer[] = [];
    let status = 'fail', message = '', cleanupPending = false;
    const errors: string[] = [];
    const operations = new Set<Promise<unknown>>();
    const retirements: Array<() => Promise<unknown>> = [];
    const deadline = performance.now() + 90_000;
    const wait = async <T>(start: () => Promise<T>, label: string, ms = deadline - performance.now()): Promise<T> => {
      if (ms <= 0) throw new Error(label + ' deadline expired');
      const operation = start(); operations.add(operation);
      void operation.then(() => operations.delete(operation), () => operations.delete(operation));
      let timer = 0;
      try { return await Promise.race([operation, new Promise<never>((_, reject) => {
        timer = window.setTimeout(() => reject(new Error(label + ' timed out')), ms);
      })]); } finally { clearTimeout(timer); }
    };
    try {
      if (!navigator.gpu) { status = 'skip'; message = 'WebGPU unavailable'; return; }
      if (!await wait(() => navigator.gpu.requestAdapter(), 'adapter')) { status = 'skip'; message = 'No WebGPU adapter'; return; }
      const f = 1 / Math.tan(0.5), near = 0.1, far = 1000;
      const projection = new Float32Array([f, 0, 0, 0, 0, f, 0, 0, 0, 0, far / (near - far), -1, 0, 0, near * far / (near - far), 0]);
      const identity = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
      const directFrame = { viewProjectionMatrix: projection, cameraPosition: [0, 0, 0] as const };
      const scene = positionedScene(), images: Uint8ClampedArray[] = [], snapshots = [];
      let noNormalTransform: Uint8ClampedArray | undefined;
      for (const compact of [false, true]) {
        const opening = createTerraStaticGlbRenderer(canvas, {
          textureTransform: 'pbr-uv0', gpuLod: true, ...(compact ? { gpuLodCompaction: true as const } : {}),
        });
        let renderer: TerraStaticGlbRenderer;
        try { renderer = await wait(() => opening, 'renderer setup'); }
        catch (error) {
          retirements.push(() => opening.then(async late => { await late.dispose(); late.device.destroy(); }, () => undefined));
          throw error;
        }
        renderers.push(renderer);
        renderer.device.addEventListener('uncapturederror', event => errors.push(event.error.message));
        void renderer.device.lost.then(info => { if (info.reason !== 'destroyed') errors.push('device lost: ' + info.message); });
        if (!compact) {
          await wait(() => renderer.setScene(positionedScene(true)), 'negative control scene');
          renderer.render(directFrame);
          await wait(() => renderer.device.queue.onSubmittedWorkDone(), 'negative control fence');
          noNormalTransform = await wait(capture, 'negative control capture');
        }
        await wait(() => renderer.setScene(scene), 'scene setup');
        if (renderer.activeDrawCount !== 4) throw new Error('Expected two primitives × two instances');
        renderer.render(directFrame);
        await wait(() => renderer.device.queue.onSubmittedWorkDone(), 'direct fence');
        images.push(await wait(capture, 'direct capture'));
        let sample: typeof renderer.gpuLodDiagnostics = null;
        for (let frame = 1; frame <= 120 && !sample; frame++) {
          const result = await wait(() => renderer.renderWithGpuLod({
            viewFromWorld: identity, projectionFromView: projection, cameraPosition: [0, 0, 0],
            timestampSeconds: frame / 60, verticalFovRadians: 1, nearPlane: near, pixelTolerance: 2000,
          }), 'LOD frame');
          if (result.mode !== 'gpu-indirect' || result.occluderDepthMode !== 'disabled' ||
              (compact ? result.compacted !== true : result.compacted !== undefined)) {
            throw new Error('Unexpected mode: ' + JSON.stringify(result));
          }
          await wait(() => renderer.device.queue.onSubmittedWorkDone(), 'LOD fence');
          await wait(() => new Promise<void>(resolve => setTimeout(resolve, 0)), 'diagnostic delivery');
          sample = renderer.gpuLodDiagnostics?.state === 'available' ? renderer.gpuLodDiagnostics : null;
        }
        if (!sample || sample.state !== 'available' || sample.visibleInstanceCount !== 4 ||
            !sample.visibleInstancesByLevel?.[0] || !sample.visibleInstancesByLevel.slice(1).some(value => value > 0) ||
            !sample.submittedTriangleInstances) throw new Error('Expected source and reduced indirect draws: ' + JSON.stringify(sample));
        snapshots.push(sample);
        images.push(await wait(capture, 'LOD capture'));
        await wait(() => renderer.dispose(), 'release canvas for next mode');
      }
      if (snapshots[0]!.submittedTriangleInstances !== snapshots[1]!.submittedTriangleInstances ||
          JSON.stringify(snapshots[0]!.visibleInstancesByLevel) !== JSON.stringify(snapshots[1]!.visibleInstancesByLevel)) throw new Error('Indirect diagnostics disagree');
      if (images.some(data => data.length !== canvas.width * canvas.height * 4 || !data.length)) throw new Error('Capture sizes differ');
      const compare = (left: Uint8ClampedArray, right: Uint8ClampedArray) => {
        let maxRgb = 0, changedPixels = 0, sum = 0;
        for (let i = 0; i < left.length; i += 4) {
          let changed = false;
          for (let c = 0; c < 3; c++) {
            const delta = Math.abs(left[i + c]! - right[i + c]!);
            maxRgb = Math.max(maxRgb, delta); sum += delta; if (delta > 2) changed = true;
          }
          if (changed) changedPixels++;
        }
        return { maxRgb, changedPixels, meanRgb: sum / (left.length / 4 * 3) };
      };
      const foreground = (data: Uint8ClampedArray) => {
        const corner = (canvas.width - 1) * 4;
        let count = 0;
        for (let i = 0; i < data.length; i += 4) if ([0, 1, 2].some(c => Math.abs(data[i + c]! - data[corner + c]!) > 3)) count++;
        return count;
      };
      if (images.some(data => foreground(data) < 20)) throw new Error('A capture lacks visible geometry');
      const regionForeground = (data: Uint8ClampedArray, from: number, to: number) => {
        const background = (canvas.width - 1) * 4;
        let count = 0;
        for (let y = Math.floor(canvas.height * 0.43); y < Math.floor(canvas.height * 0.57); y++) {
          for (let x = Math.floor(canvas.width * from); x < Math.floor(canvas.width * to); x++) {
            const at = (y * canvas.width + x) * 4;
            if ([0, 1, 2].some(c => Math.abs(data[at + c]! - data[background + c]!) > 2)) count++;
          }
        }
        return count;
      };
      const regions = images.map(data => ({ near: regionForeground(data, 0.1, 0.4), mirroredFar: regionForeground(data, 0.52, 0.68) }));
      if (regions.some(region => region.near < 4 || region.mirroredFar < 4)) throw new Error('Missing near or mirrored far foreground: ' + JSON.stringify(regions));
      if (!noNormalTransform || noNormalTransform.length !== images[0]!.length) throw new Error('Negative control capture missing');
      const normalTransformEffect = compare(images[0]!, noNormalTransform);
      if (normalTransformEffect.changedPixels < 10) throw new Error('Normal transform negative control did not differ: ' + JSON.stringify(normalTransformEffect));
      const parity = compare(images[1]!, images[3]!);
      if (parity.changedPixels) throw new Error('Legacy/compact LOD RGB mismatch: ' + JSON.stringify(parity));
      await wait(() => new Promise<void>(resolve => setTimeout(resolve, 0)), 'GPU diagnostics');
      if (errors.length) throw new Error(errors.join(' | '));
      status = 'pass'; message = 'PBR UV0 legacy/compact indirect counts and RGB match. Direct vs LOD differences are raw observations, not a quality verdict. AO sampling is not validated.\n' +
        JSON.stringify({ snapshots, regions, parity, normalTransformEffect, directVsLegacy: compare(images[0]!, images[1]!), directVsCompact: compare(images[2]!, images[3]!),
          capture: 'browser canvas PNG after queue completion; not direct GPU texture readback' }, null, 2);
    } catch (error) {
      status = 'fail'; message = String(error instanceof Error ? error.stack ?? error.message : error) +
        (errors.length ? '\nGPU diagnostics: ' + errors.join(' | ') : '');
    } finally {
      for (const renderer of renderers) retirements.push(() => renderer.dispose());
      const cleanup = settleLongBenchmarkCleanup([...operations], retirements, () => {
        for (const renderer of renderers) renderer.device.destroy();
      });
      let timedOut = false;
      try { await wait(() => cleanup, 'cleanup', 5000); }
      catch (error) { cleanupPending = true; timedOut = /timed out/.test(String(error)); status = 'fail'; message += '\nCleanup pending or failed: ' + String(error); }
      const publish = () => { output.dataset.state = status; output.textContent = status.toUpperCase() + ': ' + message; };
      publish(); button.disabled = cleanupPending;
      if (timedOut) void cleanup.then(() => {
        message += '\nLate cleanup completed; devices released.'; publish(); button.disabled = false;
      }, error => { message += '\nLate cleanup failed: ' + String(error); publish(); });
    }
  })();
});
