import { createTerraStaticGlbRenderer, type TerraStaticGlbRenderer } from '../src/terra/renderer/static/static-glb-renderer.ts';
import { lodShadowFixture } from './terra-public-lod-shadow-fixture.ts';
import { settleLongBenchmarkCleanup } from './terra-public-gpu-lod-1080p-cleanup.ts';

const output = document.querySelector<HTMLPreElement>('#result')!;
const button = document.querySelector<HTMLButtonElement>('#run')!;
const canvas = document.querySelector<HTMLCanvasElement>('#canvas')!;
const compactOption = document.querySelector<HTMLInputElement>('#compact')!;
function bounded<T>(start: () => Promise<T>, ms: number, label: string): Promise<T> {
  if (ms <= 0) return Promise.reject(new Error(label + ' deadline expired'));
  let timer = 0;
  return Promise.race([start(), new Promise<never>((_, reject) => {
    timer = window.setTimeout(() => reject(new Error(label + ' timed out')), ms);
  })]).finally(() => clearTimeout(timer));
}
button.addEventListener('click', () => {
  const compact = compactOption.checked;
  button.disabled = true; compactOption.disabled = true; output.dataset.state = 'running'; output.textContent = 'RUNNING';
  void (async () => {
    let renderer: TerraStaticGlbRenderer | undefined, injected: TerraStaticGlbRenderer | undefined;
    let injectedDevice: GPUDevice | undefined;
    let cleanupPending = false;
    const errors: string[] = [];
    const operations = new Set<Promise<unknown>>();
    const retirements: Array<() => Promise<unknown>> = [];
    let status = 'fail', message = '';
    const deadline = performance.now() + 60_000;
    const wait = <T>(start: () => Promise<T>, label: string) => bounded(() => {
      const operation = start(); operations.add(operation);
      void operation.then(() => operations.delete(operation), () => operations.delete(operation));
      return operation;
    }, deadline - performance.now(), label);
    try {
      if (!navigator.gpu) { status = 'skip'; message = 'WebGPU unavailable'; return; }
      const adapter = await wait(() => navigator.gpu.requestAdapter(), 'adapter');
      if (!adapter) { status = 'skip'; message = 'No WebGPU adapter'; return; }
      const pendingDevice = adapter.requestDevice();
      try { injectedDevice = await wait(() => pendingDevice, 'injected device'); }
      catch (error) { retirements.push(() => pendingDevice.then(late => late.destroy(), () => undefined)); throw error; }
      const device = injectedDevice;
      device.addEventListener('uncapturederror', event => errors.push('injected GPU error: ' + event.error.message));
      void device.lost.then(info => errors.push('injected device lost: ' + info.reason + ' ' + info.message));
      if (device.features.has('timestamp-query')) throw new Error('Injected device unexpectedly enables timestamp-query');
      const injectedCanvas = document.querySelector<HTMLCanvasElement>('#injected')!;
      const pendingInjected = createTerraStaticGlbRenderer(injectedCanvas, { device, gpuLod: true,
        directionalShadow: { mapSize: 256 }, directLighting: 'bounded', textureTransform: 'pbr-uv0',
        gpuTiming: { sampleEvery: 1, coverage: 'lod-passes-and-shadow' } });
      try { injected = await wait(() => pendingInjected, 'injected renderer'); }
      catch (error) { retirements.push(() => pendingInjected.then(late => late.dispose(), () => undefined)); throw error; }
      await wait(() => injected!.setScene(lodShadowFixture()), 'injected scene');
      const f0 = 1 / Math.tan(0.5), n0 = 0.1, z0 = 1000;
      const projection0 = new Float32Array([f0,0,0,0, 0,f0,0,0, 0,0,z0/(n0-z0),-1, 0,0,n0*z0/(n0-z0),0]);
      const identity0 = new Float32Array([1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1]);
      const noFeatureResult = await wait(() => injected!.renderWithGpuLodAndDirectionalShadow({
        viewFromWorld: identity0, projectionFromView: projection0, cameraPosition: [0,0,0], timestampSeconds: 0,
        verticalFovRadians: 1, nearPlane: n0, pixelTolerance: 2000,
      }, { direction: [0.7,0,1], radiance: [1,1,1] }), 'injected combined frame');
      if (noFeatureResult.mode !== 'gpu-indirect-shadow') throw new Error('Injected combined fallback: ' + JSON.stringify(noFeatureResult));
      await wait(() => device.queue.onSubmittedWorkDone(), 'injected GPU fence');
      await wait(() => new Promise<void>(resolve => setTimeout(resolve, 0)), 'injected diagnostics');
      if (errors.length) throw new Error(errors.join(' | '));
      if (injected.gpuTimingStatus.state !== 'unavailable' || injected.gpuTimingStatus.sample !== null)
        throw new Error('Disabled timestamp-query returned timing: ' + JSON.stringify(injected.gpuTimingStatus));
      if (performance.now() >= deadline) throw new Error('renderer setup deadline expired');
      const pending = createTerraStaticGlbRenderer(canvas, { gpuLod: true, ...(compact ? { gpuLodCompaction: true as const } : {}),
        directionalShadow: { mapSize: 256 }, directLighting: 'bounded', textureTransform: 'pbr-uv0', gpuTiming: { sampleEvery: 1, coverage: 'lod-passes-and-shadow' } });
      try { renderer = await wait(() => pending, 'renderer setup'); }
      catch (error) {
        retirements.push(() => pending.then(async late => { await late.dispose(); late.device.destroy(); }, () => undefined));
        throw error;
      }
      const owned = renderer;
      owned.device.addEventListener('uncapturederror', event => errors.push('GPU error: ' + event.error.message));
      void owned.device.lost.then(info => errors.push('device lost: ' + info.reason + ' ' + info.message));
      await wait(() => owned.setScene(lodShadowFixture()), 'scene setup');
      const f = 1 / Math.tan(0.5), near = 0.1, far = 1000;
      const projection = new Float32Array([f, 0, 0, 0, 0, f, 0, 0, 0, 0, far / (near - far), -1, 0, 0, near * far / (near - far), 0]);
      const identity = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
      let matched: NonNullable<TerraStaticGlbRenderer['gpuTimingStatus']['sample']> | undefined;
      for (let frame = 1; frame <= 100; frame++) {
        const outcome = await wait(() => owned.renderWithGpuLodAndDirectionalShadow({
          viewFromWorld: identity, projectionFromView: projection, cameraPosition: [0, 0, 0],
          timestampSeconds: frame / 60, verticalFovRadians: 1, nearPlane: near, pixelTolerance: 2000,
        }, { direction: [0.7, 0, 1], radiance: [1, 1, 1] }), 'LOD render');
        if (outcome.mode !== 'gpu-indirect-shadow') throw new Error('GPU LOD fallback: ' + outcome.reason);
        if (outcome.shadowCasterGeometry !== 'source' || outcome.occluderDepthMode !== 'disabled' || (compact ? outcome.compacted !== true : outcome.compacted !== undefined)) {
          throw new Error('Unexpected LOD mode: ' + JSON.stringify(outcome));
        }
        const frameId = owned.lastFrameDiagnostics?.frameId;
        if (!Number.isSafeInteger(frameId) || !frameId) throw new Error('Missing submitted frame ID');
        await wait(() => owned.device.queue.onSubmittedWorkDone(), 'GPU fence');
        if (!owned.device.features.has('timestamp-query')) {
          await wait(() => new Promise<void>(resolve => setTimeout(resolve, 0)), 'GPU diagnostic delivery');
          if (errors.length) throw new Error(errors.join(' | '));
          const state = owned.gpuTimingStatus;
          if (state.state !== 'unavailable' || state.reason !== 'timestamp-query was not enabled on this device' || state.sample !== null) {
            throw new Error('Missing-feature state mismatch: ' + JSON.stringify(state));
          }
          status = 'skip'; message = 'LOD rendered; timestamp-query unavailable on enabled device'; return;
        }
        for (let poll = 0; poll < 20; poll++) {
          await wait(() => new Promise<void>(resolve => setTimeout(resolve, 5)), 'timestamp publication');
          const timing = owned.gpuTimingStatus;
          if (timing.state === 'unavailable' || timing.state === 'lost') throw new Error('Timing failed: ' + JSON.stringify(timing));
          const sample = timing.sample;
          const lod = owned.gpuLodDiagnostics;
          if (sample?.mode === 'gpu-indirect' && sample.frameId === frameId && lod?.state === 'available' &&
              sample.sceneGeneration === lod.sceneGeneration) { matched = sample; break; }
        }
        if (matched) break;
      }
      if (!matched || matched.mode !== 'gpu-indirect' || matched.coverage !== 'lod-passes-and-shadow' ||
          matched.unit !== 'nanoseconds' || !Number.isSafeInteger(matched.sceneGeneration) || matched.sceneGeneration < 1 ||
          !Number.isSafeInteger(matched.frameId) || matched.frameId < 1 ||
          !Number.isSafeInteger(matched.selectorPassCount) || matched.selectorPassCount < 1 ||
          ![matched.shadowDuration, matched.duration, matched.selectorDuration, matched.selectorQueueSpan, matched.depthDuration,
            matched.pyramidDuration, matched.occlusionDuration, matched.indirectDuration, matched.composerDuration]
            .every(value => Number.isSafeInteger(value) && value >= 0) ||
          (compact ? !Number.isSafeInteger(matched.compactionDuration) || matched.compactionDuration! < 0 : matched.compactionDuration !== null)) {
        throw new Error('Missing valid matching LOD pass timing sample: ' + JSON.stringify(owned.gpuTimingStatus));
      }
      if (errors.length) throw new Error(errors.join(' | '));
      status = 'pass'; message = 'Actual combined LOD + shadow pass timestamps (not whole-frame GPU time):\n' +
        JSON.stringify({ timing: matched, lod: owned.gpuLodDiagnostics }, null, 2);
    } catch (error) {
      status = 'fail'; message = (error instanceof Error ? error.stack ?? error.message : String(error)) +
        (errors.length ? '\nGPU diagnostics: ' + errors.join(' | ') : '');
    } finally {
      if (renderer) retirements.push(() => renderer!.dispose());
      if (injected) retirements.push(() => injected!.dispose());
      const cleanup = settleLongBenchmarkCleanup([...operations], retirements, () => { renderer?.device.destroy(); injectedDevice?.destroy(); });
      let timedOut = false;
      try { await bounded(() => cleanup, 5000, 'cleanup'); }
      catch (error) {
        cleanupPending = true; timedOut = error instanceof Error && /timed out/.test(error.message);
        status = 'fail'; message += '\nCleanup pending or failed: ' + String(error);
      }
      const publish = () => { output.dataset.state = status; output.textContent = status.toUpperCase() + ': ' + message; };
      publish(); button.disabled = cleanupPending; compactOption.disabled = cleanupPending;
      if (timedOut) void cleanup.then(() => {
        message += '\nLate cleanup completed; device released.'; publish(); button.disabled = false; compactOption.disabled = false;
      }, error => { message += '\nLate cleanup failed: ' + String(error); publish(); });
    }
  })();
});
