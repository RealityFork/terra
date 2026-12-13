import { createTerraStaticGlbRenderer, type TerraStaticGlbRenderer } from '../src/terra/renderer/static/static-glb-renderer.ts';
import { buildStaticRendererGlb } from './terra-static-glb-renderer-fixture.ts';
import { buildPublicGpuLodScaleGlb } from './terra-public-gpu-lod-scale-fixture.ts';
import { settleLongBenchmarkCleanup } from './terra-public-gpu-lod-1080p-cleanup.ts';

const button = document.querySelector<HTMLButtonElement>('#run')!;
const output = document.querySelector<HTMLPreElement>('#result')!;
const main = document.querySelector<HTMLCanvasElement>('#main')!;
const injectedCanvas = document.querySelector<HTMLCanvasElement>('#injected')!;
const identity = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
const heavy = document.body.dataset.workload === 'scale';
const focal = 1 / Math.tan(0.5), near = 0.1, far = 1000;
const projection = new Float32Array([focal, 0, 0, 0, 0, focal, 0, 0, 0, 0, far / (near - far), -1, 0, 0, near * far / (near - far), 0]);
const frame = heavy ? { viewProjectionMatrix: projection, cameraPosition: [0, 0, 0] as const } :
  { viewProjectionMatrix: identity, cameraPosition: [0, 0, 5] as const };

button.addEventListener('click', () => {
  button.disabled = true; output.dataset.state = 'running'; output.textContent = 'RUNNING';
  void (async () => {
    const deadline = performance.now() + 45_000;
    const operations = new Set<Promise<unknown>>();
    const retirements: Array<() => Promise<unknown>> = [];
    const errors: string[] = [];
    let renderer: TerraStaticGlbRenderer | undefined, injected: TerraStaticGlbRenderer | undefined;
    let injectedDevice: GPUDevice | undefined, state = 'fail', message = '';
    const bounded = async <T>(start: () => Promise<T>, label: string): Promise<T> => {
      const remaining = deadline - performance.now();
      if (remaining <= 0) throw new Error(label + ' deadline expired');
      const operation = start(); operations.add(operation);
      void operation.then(() => operations.delete(operation), () => operations.delete(operation));
      let timer = 0;
      try { return await Promise.race([operation, new Promise<never>((_, reject) => {
        timer = window.setTimeout(() => reject(new Error(label + ' timed out')), remaining);
      })]); } finally { clearTimeout(timer); }
    };
    try {
      if (!navigator.gpu) { state = 'skip'; message = 'WebGPU unavailable'; return; }
      const pending = createTerraStaticGlbRenderer(main, { gpuTiming: { sampleEvery: 1 } });
      try { renderer = await bounded(() => pending, 'renderer setup'); }
      catch (error) { retirements.push(() => pending.then(async late => { await late.dispose(); late.device.destroy(); }, () => undefined)); throw error; }
      const owned = renderer;
      owned.device.addEventListener('uncapturederror', event => errors.push(event.error.message));
      void owned.device.lost.then(info => errors.push('device lost: ' + info.reason + ' ' + info.message));
      await bounded(() => owned.setScene(heavy ? buildPublicGpuLodScaleGlb() : buildStaticRendererGlb()), 'scene setup');
      if (heavy && owned.activeDrawCount !== 1024) throw new Error('Scale scene must contain 1024 draws');
      if (heavy) {
        for (let index = 0; index < 2; index++) {
          owned.render(frame);
          await bounded(() => owned.device.queue.onSubmittedWorkDone(), 'warmup completion');
          await bounded(() => new Promise<void>(resolve => setTimeout(resolve, 0)), 'warmup publication');
        }
      }
      const submittedIds = new Set<number>();
      let sample: typeof owned.gpuTimingStatus.sample = null;
      for (let index = 0; index < 8 && !sample && owned.gpuTimingStatus.state !== 'unavailable'; index++) {
        owned.render(frame);
        const id = owned.lastFrameDiagnostics?.frameId;
        if (id !== undefined) submittedIds.add(id);
        await bounded(() => owned.device.queue.onSubmittedWorkDone(), 'direct completion');
        await bounded(() => new Promise<void>(resolve => setTimeout(resolve, 0)), 'sample publication');
        const candidate = owned.gpuTimingStatus.sample;
        sample = candidate && submittedIds.has(candidate.frameId) ? candidate : null;
      }
      const timing = owned.gpuTimingStatus;
      if (timing.state === 'unavailable') {
        if (timing.reason !== 'timestamp-query was not enabled on this device') throw new Error('Timing unexpectedly unavailable: ' + timing.reason);
        state = 'skip'; message = 'timestamp-query not enabled on the created device: ' + timing.reason;
      } else {
        if (timing.state !== 'available' || !sample || sample.coverage !== 'color-pass' ||
            sample.mode !== 'direct' || sample.unit !== 'nanoseconds' ||
            !Number.isSafeInteger(sample.frameId) || !submittedIds.has(sample.frameId) ||
            !Number.isSafeInteger(sample.sceneGeneration) || sample.sceneGeneration < 0 ||
            !Number.isSafeInteger(sample.duration) || sample.duration < 0) {
          throw new Error('Invalid direct timing sample: ' + JSON.stringify(timing));
        }
        if (heavy && owned.lastFrameDiagnostics?.sourceTriangleInstances !== 5_120_000) throw new Error('Scale triangle-instance count changed');
        state = 'pass'; message = (heavy ? 'Scale scene 5,000 triangles × 1,024 instances; at most 10 frames. ' : '') + 'Direct color-pass sample: ' + JSON.stringify(sample) +
          '; zero is allowed at limited timestamp precision.';
      }
      const adapter = await bounded(() => navigator.gpu.requestAdapter(), 'injected adapter');
      if (!adapter) throw new Error('No second adapter for injected-device check');
      const pendingDevice = adapter.requestDevice();
      try { injectedDevice = await bounded(() => pendingDevice, 'injected device'); }
      catch (error) { retirements.push(() => pendingDevice.then(late => late.destroy(), () => undefined)); throw error; }
      const shared = injectedDevice;
      shared.addEventListener('uncapturederror', event => errors.push('injected device: ' + event.error.message));
      void shared.lost.then(info => errors.push('injected device lost: ' + info.reason + ' ' + info.message));
      if (shared.features.has('timestamp-query')) throw new Error('Injected test device unexpectedly enables optional timestamp feature');
      const pendingInjected = createTerraStaticGlbRenderer(injectedCanvas, { device: shared, gpuTiming: { sampleEvery: 1 } });
      try { injected = await bounded(() => pendingInjected, 'injected renderer'); }
      catch (error) { retirements.push(() => pendingInjected.then(late => late.dispose(), () => undefined)); throw error; }
      if (injected.gpuTimingStatus.state !== 'unavailable') throw new Error('Injected device without timestamp-query must report unavailable');
      await bounded(() => injected!.setScene(buildStaticRendererGlb()), 'injected scene');
      injected.render(frame);
      await bounded(() => shared.queue.onSubmittedWorkDone(), 'injected direct completion');
      // Allow asynchronous device error events to arrive; this does not replace an error scope.
      await bounded(() => new Promise<void>(resolve => setTimeout(resolve, 20)), 'GPU error grace period');
      if (errors.length) throw new Error('GPU errors: ' + errors.join(' | '));
      message += '\\nInjected device without feature: unavailable; direct frame submitted.';
    } catch (error) {
      state = 'fail'; message = error instanceof Error ? error.stack ?? error.message : String(error);
    } finally {
      if (renderer) retirements.push(() => renderer!.dispose());
      if (injected) retirements.push(() => injected!.dispose());
      const cleanup = settleLongBenchmarkCleanup([...operations], retirements, () => { renderer?.device.destroy(); injectedDevice?.destroy(); });
      let timer = 0;
      try {
        await Promise.race([cleanup, new Promise<never>((_, reject) => { timer = window.setTimeout(() => reject(new Error('cleanup pending')), 5000); })]);
        output.dataset.state = state; output.textContent = state.toUpperCase() + ': ' + message;
        button.disabled = false;
      } catch (error) {
        output.dataset.state = 'fail'; output.textContent = 'FAIL: ' + message + '\\nCleanup pending/failed: ' + String(error);
        void cleanup.then(() => { output.textContent += '\\nLate cleanup completed.'; button.disabled = false; },
          failure => { output.textContent += '\\nLate cleanup failed: ' + String(failure); });
      } finally { clearTimeout(timer); }
    }
  })();
});
