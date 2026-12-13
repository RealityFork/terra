import { parseStaticSceneGLB, type StaticSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';
import { createViewerPatchGiEmissiveSampleGlb } from './support/terra/viewer/viewer-patch-gi-emissive-sample.ts';
import { createTerraPatchGiGlbSceneController } from '../src/terra/gi/patch/patch-gi-glb-controller.ts';
import type { TerraPatchGiSurfaceSample } from '../src/terra/gi/patch/patch-diffuse-gi-interpolation.ts';
import {
  createTerraPatchGiGlbGpuFrameCoordinator,
  type TerraPatchGiGlbGpuFrame,
} from '../src/terra/gi/patch/patch-gi-glb-gpu-frame-coordinator.ts';
import { prepareViewerPatchGiScene } from '../src/terra/viewer/viewer-patch-gi-scene-adapter.ts';
import type { TerraDiffusePatch } from '../src/terra/gi/patch/patch-diffuse-gi.ts';

function fixtureSamples(patches: readonly TerraDiffusePatch[]): TerraPatchGiSurfaceSample[] {
  return patches.map(patch => ({
    position: [
      Math.fround(patch.center[0] + patch.normal[0] * 0.05),
      Math.fround(patch.center[1] + patch.normal[1] * 0.05),
      Math.fround(patch.center[2] + patch.normal[2] * 0.05),
    ],
    normal: patch.normal,
  }));
}

function light(x: number) {
  return {
    kind: 'point' as const,
    light: { position: [x, 0, 0] as const, intensity: [8, 6, 4] as const },
  };
}

async function readSurface(
  device: GPUDevice,
  frame: TerraPatchGiGlbGpuFrame,
): Promise<Float32Array> {
  const byteLength = frame.surfaceSampleCount * 16;
  const readback = device.createBuffer({
    label: 'GI frame coordinator fixture readback',
    size: byteLength,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  try {
    const encoder = device.createCommandEncoder({ label: 'GI fixture explicit readback' });
    encoder.copyBufferToBuffer(frame.surfaceRadianceBuffer, 0, readback, 0, byteLength);
    device.queue.submit([encoder.finish()]);
    await readback.mapAsync(GPUMapMode.READ);
    const result = new Float32Array(readback.getMappedRange().slice(0));
    readback.unmap();
    return result;
  } finally {
    try { readback.destroy(); } catch { /* device loss */ }
  }
}

function compareGpuToCpu(actual: Float32Array, expected: Float32Array, label: string): number {
  let maxError = 0;
  for (let sample = 0; sample < expected.length / 3; sample += 1) {
    for (let channel = 0; channel < 3; channel += 1) {
      const gpu = actual[sample * 4 + channel]!;
      const cpu = expected[sample * 3 + channel]!;
      const error = Math.abs(gpu - cpu);
      maxError = Math.max(maxError, error);
      if (!Number.isFinite(gpu) || error > Math.max(3e-4, Math.abs(cpu) * 1.2e-3)) {
        throw new Error(label + ' GPU/CPU mismatch at sample ' + sample + '/' + channel +
          ': GPU=' + gpu + ', CPU=' + cpu + ', absError=' + error);
      }
    }
    if (actual[sample * 4 + 3] !== 1) {
      throw new Error(label + ' output alpha must mark sample ' + sample + ' valid');
    }
  }
  return maxError;
}

export async function runTerraPatchGiGlbGpuFrameCoordinatorFixture(): Promise<string> {
  if (!navigator.gpu) throw new Error('WebGPU is unavailable');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('No WebGPU adapter is available');
  const timestampSupported = adapter.features.has('timestamp-query');
  const requiredFeatures: GPUFeatureName[] = timestampSupported ? ['timestamp-query'] : [];
  const device = await adapter.requestDevice({ requiredFeatures });
  const uncaptured: string[] = [];
  const diagnosticFrameStatuses: string[] = [];
  const diagnosticResults: string[] = [];
  const onError = (event: Event) => uncaptured.push((event as GPUUncapturedErrorEvent).error.message);
  device.addEventListener('uncapturederror', onError);
  let gpu: Awaited<ReturnType<typeof createTerraPatchGiGlbGpuFrameCoordinator>> | undefined;
  const cpu = createTerraPatchGiGlbSceneController({
    historyWeight: 0.6,
    spatialFilter: { radius: 5, minNormalDot: -0.25 },
    surfaceInterpolation: { radius: 5, minNormalDot: -0.25 },
  });
  try {
    const scene = parseStaticSceneGLB(
      createViewerPatchGiEmissiveSampleGlb(),
      undefined,
      { emissiveStrengthHandling: 'external' },
    );
    const sampleSource = prepareViewerPatchGiScene(scene);
    const samples = fixtureSamples(sampleSource.patches);
    if (samples.length < 1 || samples.length > 128) {
      throw new Error('real parsed GLB must provide 1..128 supported surface samples');
    }
    const coordinatorOptions = {
      patchCapacity: 128,
      blockerCapacity: 256,
      surfaceSampleCapacity: 128,
      historyWeight: 0.6,
      samplesPerReceiver: 0,
      spatialFilter: { radius: 5, minNormalDot: -0.25 },
      surfaceInterpolation: { radius: 5, minNormalDot: -0.25 },
      diagnostics: { readbackSlots: 2, maxAgeFrames: 4 },
    };
    gpu = await createTerraPatchGiGlbGpuFrameCoordinator(device, coordinatorOptions);

    const run = async (
      inputScene: StaticSceneGLB,
      directLight: ReturnType<typeof light> | undefined,
      label: string,
    ) => {
      const cpuFrame = cpu.evaluate(inputScene, samples, { directLight });
      const gpuFrame = await gpu!.submitFrame(inputScene, samples, { directLight });
      diagnosticFrameStatuses.push(gpuFrame.diagnostics?.status ?? 'not-requested');
      if (cpuFrame.usedTemporalHistory !== gpuFrame.usedTemporalHistory) {
        throw new Error(label + ' history validity differs between CPU and GPU snapshots');
      }
      const actual = await readSurface(device, gpuFrame);
      diagnosticResults.push(...gpu!.pollDiagnostics().map(result => result.status + ':' + result.frameIndex));
      const maxError = compareGpuToCpu(actual, cpuFrame.surfaceIndirectRadiance, label);
      return { cpuFrame, maxError, actual };
    };

    const first = await run(scene, light(0), 'emissive + point direct');
    if (!first.cpuFrame.hasOutgoingSource || !first.cpuFrame.surfaceIndirectRadiance.some(value => value > 0)) {
      throw new Error('generated GLB must exercise nonzero source and indirect surface output');
    }
    const same = await run(scene, light(0), 'stable scene and light');
    if (!same.cpuFrame.usedTemporalHistory) throw new Error('unchanged scene/light should retain temporal history');
    const moved = await run(scene, light(2), 'moved point source');
    if (moved.cpuFrame.usedTemporalHistory) throw new Error('moving the source must invalidate history');

    const darkScene: StaticSceneGLB = {
      ...scene,
      materials: scene.materials.map(material => ({
        ...material,
        emissiveFactor: new Float32Array([0, 0, 0]),
        emissiveStrength: 1,
      })),
    };
    const dark = await run(darkScene, undefined, 'no outgoing source');
    if (dark.cpuFrame.usedTemporalHistory || dark.cpuFrame.hasOutgoingSource ||
        dark.cpuFrame.surfaceIndirectRadiance.some(value => value !== 0) ||
        !dark.actual.every((value, index) => index % 4 === 3 ? value === 1 : value === 0)) {
      throw new Error('source removal must reset history and return exact black without ambient fallback');
    }
    await device.queue.onSubmittedWorkDone();
    diagnosticResults.push(...gpu!.pollDiagnostics().map(result => result.status + ':' + result.frameIndex));
    if (uncaptured.length) throw new Error('uncaptured WebGPU errors: ' + uncaptured.join('; '));
    return [
      'PASS: parsed GLB → one encoder with solve → temporal → spatial → surface interpolation.',
      'Checks: direct/emissive source, unchanged history, moved-light invalidation, and no-source exact black.',
      'GPU/CPU surface max absolute errors: ' +
        [first.maxError, same.maxError, moved.maxError, dark.maxError].map(value => value.toExponential(3)).join(', '),
      'No per-frame GI readback is performed by the coordinator; this fixture adds readback only for comparison and waits for the queue only at fixture end.',
      'Optional timestamp-query: adapter=' + (timestampSupported ? 'supported' : 'unsupported') +
        ', frame statuses=' + diagnosticFrameStatuses.join(',') +
        ', async results=' + (diagnosticResults.join(',') || 'pending/none') +
        '. Timings cover only the four compute passes, not CPU preparation, queue latency, or presentation.',
      'Limits: 128 patches, 256 blocker triangles, 128 surface samples, explicit GPU storage/workgroup/128 KiB owned-buffer checks; diagnostics use a separate fixed 2-slot × 128-byte ring.',
      'This verifies a bounded prototype data path only; it does not prove image-space material reconstruction, quality, denoising, speed, or full GI.',
    ].join('\n');
  } finally {
    cpu.dispose();
    await gpu?.dispose();
    device.removeEventListener('uncapturederror', onError);
    try { device.destroy(); } catch { /* cleanup */ }
  }
}

const status = document.querySelector<HTMLElement>('#status');
if (!status) throw new Error('Missing #status');
void runTerraPatchGiGlbGpuFrameCoordinatorFixture().then(message => {
  status.textContent = message;
  status.dataset.state = 'pass';
}).catch((error: unknown) => {
  status.textContent = 'FAIL · ' + (error instanceof Error ? error.message : String(error));
  status.dataset.state = 'fail';
});
