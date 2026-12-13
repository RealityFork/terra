import { createTerraStaticGlbRenderer, type TerraStaticGlbRenderer } from '../src/terra/renderer/static/static-glb-renderer.ts';
import { morphBoundsFixture } from './terra-public-morph-bounds-fixture.ts';
import { settleLongBenchmarkCleanup } from './terra-public-gpu-lod-1080p-cleanup.ts';

const canvas = document.querySelector<HTMLCanvasElement>('#canvas')!;
const button = document.querySelector<HTMLButtonElement>('#run')!;
const output = document.querySelector<HTMLPreElement>('#result')!;
const frame = { viewProjectionMatrix: new Float32Array([1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]), cameraPosition: [0,0,5] as const };

button.addEventListener('click', () => {
  button.disabled = true; output.dataset.state = 'running'; output.textContent = 'RUNNING';
  void (async () => {
    let renderer: TerraStaticGlbRenderer | undefined, status = 'fail', message = '', pending = false;
    const errors: string[] = [], operations = new Set<Promise<unknown>>(), retirements: Array<() => Promise<unknown>> = [];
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
      const opening = createTerraStaticGlbRenderer(canvas, { morphSkinPnt: 'single-draw' });
      try { renderer = await wait(() => opening, 'renderer setup'); }
      catch (error) { retirements.push(() => opening.then(async late => { await late.dispose(); late.device.destroy(); }, () => undefined)); throw error; }
      const target = renderer;
      target.device.addEventListener('uncapturederror', event => errors.push(event.error.message));
      void target.device.lost.then(info => { if (info.reason !== 'destroyed') errors.push('device lost: ' + info.message); });
      await wait(() => target.setScene(morphBoundsFixture()), 'scene');
      if ((await wait(() => target.getMorphSkinWorldBounds(), 'before render')).state !== 'unavailable') throw new Error('Bounds before first pose must be unavailable');
      const check = async (label: string, expectedMin: number[], expectedMax: number[]) => {
        const result = await wait(() => target.getMorphSkinWorldBounds(), label);
        if (result.state !== 'ready') throw new Error(label + ': ' + JSON.stringify(result));
        for (let axis = 0; axis < 3; axis++) {
          const min = result.bounds.min[axis]!, max = result.bounds.max[axis]!;
          if (!Number.isFinite(min) || !Number.isFinite(max) || Math.abs(min - expectedMin[axis]!) > .002 ||
              Math.abs(max - expectedMax[axis]!) > .002) throw new Error(label + ' unexpected bounds: ' + JSON.stringify({ result, expectedMin, expectedMax }));
        }
        return result;
      };
      target.render(frame);
      const first = await check('initial pose', [1.65,.7,0], [2.35,1.35,0]);
      await wait(() => target.setMorphSkinTime(1, { loop: false }), 'sample pose');
      const dirty = await wait(() => target.getMorphSkinWorldBounds(), 'unrendered pose');
      if (dirty.state !== 'unavailable') throw new Error('Unrendered changed pose must not return prior bounds: ' + JSON.stringify(dirty));
      target.render(frame);
      const second = await check('animated pose', [1.96,.64,0], [2.48,1.36,.05]);
      if (second.poseRevision === first.poseRevision || second.frameId === first.frameId) throw new Error('Pose and frame identities did not advance');
      const tiny = await wait(() => target.getMorphSkinWorldBounds({ maxReadbackBytes: 1 }), 'budget');
      if (tiny.state !== 'unavailable') throw new Error('Small readback budget must fail closed');
      let changedDone = false, captureBeforeChange = false;
      const oldCapture = target.getMorphSkinWorldBounds();
      operations.add(oldCapture);
      void oldCapture.then(() => { captureBeforeChange = !changedDone; operations.delete(oldCapture); }, () => operations.delete(oldCapture));
      const changed = target.setMorphSkinTime(.5, { loop: false });
      void changed.then(() => { changedDone = true; }, () => {});
      await wait(() => changed, 'change pose during readback');
      const stale = await wait(() => oldCapture, 'stale capture');
      if (stale.state !== 'stale' && !(captureBeforeChange && stale.state === 'ready')) {
        throw new Error('Changed pose must stale an outstanding capture: ' + JSON.stringify({ stale, captureBeforeChange }));
      }
      await wait(() => target.setMorphSkinTime(1, { loop: false }), 'restore pose');
      target.render(frame);
      const restored = await check('restored pose', [1.96,.64,0], [2.48,1.36,.05]);
      const firstFrame = restored.frameId;
      target.render(frame);
      const repeated = await check('same pose rerender', [1.96,.64,0], [2.48,1.36,.05]);
      if (repeated.poseRevision !== restored.poseRevision || repeated.frameId === firstFrame) throw new Error('Same pose revision/frame identity mismatch');
      await wait(() => new Promise<void>(resolve => setTimeout(resolve, 0)), 'GPU diagnostics');
      if (errors.length) throw new Error(errors.join(' | '));
      status = 'pass'; message = JSON.stringify({ first, second, repeated, tiny, staleRace: { state: stale.state, captureBeforeChange },
        scope: 'advisory bounds for a three-vertex synthetic morph+skin pose; not conservative GPU occlusion bounds' }, null, 2);
    } catch (error) {
      status = 'fail'; message = String(error instanceof Error ? error.stack ?? error.message : error) + (errors.length ? '\n' + errors.join(' | ') : '');
    } finally {
      if (renderer) retirements.push(() => renderer!.dispose());
      const cleanup = settleLongBenchmarkCleanup([...operations], retirements, () => renderer?.device.destroy());
      let timedOut = false;
      try { await wait(() => cleanup, 'cleanup', 5000); }
      catch (error) { pending = true; timedOut = /timed out/.test(String(error)); status = 'fail'; message += '\nCleanup pending or failed: ' + String(error); }
      const publish = () => { output.dataset.state = status; output.textContent = status.toUpperCase() + ': ' + message; };
      publish(); button.disabled = pending;
      if (timedOut) void cleanup.then(() => { message += '\nLate cleanup completed.'; publish(); button.disabled = false; },
        error => { message += '\nLate cleanup failed: ' + String(error); publish(); });
    }
  })();
});
