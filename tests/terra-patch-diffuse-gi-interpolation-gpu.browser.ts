import { parseStaticSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';
import { createViewerPatchGiEmissiveSampleGlb } from './support/terra/viewer/viewer-patch-gi-emissive-sample.ts';
import { prepareViewerPatchGiScene } from '../src/terra/viewer/viewer-patch-gi-scene-adapter.ts';
import {
  solveTerraDiffusePatchGiCpu,
  type TerraDiffusePatch,
} from '../src/terra/gi/patch/patch-diffuse-gi.ts';
import { createTerraPatchDiffuseGiGpuPass } from '../src/terra/gi/patch/patch-diffuse-gi-gpu.ts';
import {
  interpolateTerraPatchGiSurfaceSamplesCpu,
  type TerraPatchGiSurfaceSample,
} from '../src/terra/gi/patch/patch-diffuse-gi-interpolation.ts';
import { createTerraPatchGiInterpolationGpuPass } from '../src/terra/gi/patch/patch-diffuse-gi-interpolation-gpu.ts';

function samplesFor(patches: readonly TerraDiffusePatch[]): TerraPatchGiSurfaceSample[] {
  return patches.map(patch => ({
    position: [
      Math.fround(patch.center[0] + patch.normal[0] * 0.05),
      Math.fround(patch.center[1] + patch.normal[1] * 0.05),
      Math.fround(patch.center[2] + patch.normal[2] * 0.05),
    ],
    normal: patch.normal,
  }));
}

async function readMapped(buffer: GPUBuffer): Promise<Float32Array> {
  await buffer.mapAsync(GPUMapMode.READ);
  const result = new Float32Array(buffer.getMappedRange().slice(0));
  buffer.unmap();
  return result;
}

export async function runTerraPatchGiInterpolationGpuFixture(): Promise<string> {
  if (!navigator.gpu) throw new Error('WebGPU is unavailable');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('No WebGPU adapter is available');
  const device = await adapter.requestDevice();
  const errors: string[] = [];
  const onError = (event: Event) => errors.push((event as GPUUncapturedErrorEvent).error.message);
  device.addEventListener('uncapturederror', onError);
  const owned: GPUBuffer[] = [];
  let solvePass: Awaited<ReturnType<typeof createTerraPatchDiffuseGiGpuPass>> | undefined;
  let interpolationPass: Awaited<ReturnType<typeof createTerraPatchGiInterpolationGpuPass>> | undefined;
  let edgePass: Awaited<ReturnType<typeof createTerraPatchGiInterpolationGpuPass>> | undefined;
  const makeBuffer = (label: string, size: number, usage: GPUBufferUsageFlags): GPUBuffer => {
    const buffer = device.createBuffer({ label, size, usage });
    owned.push(buffer);
    return buffer;
  };
  try {
    const parsed = parseStaticSceneGLB(
      createViewerPatchGiEmissiveSampleGlb(),
      undefined,
      { emissiveStrengthHandling: 'external' },
    );
    const prepared = prepareViewerPatchGiScene(parsed, {
      directLight: {
        kind: 'directional',
        light: { directionToLight: [0, 1, 0], irradiance: [2, 2, 2] },
      },
    });
    const patches = prepared.patches;
    const triangles = prepared.blockerTriangles;
    const samples = samplesFor(patches);
    const expectedBounce = solveTerraDiffusePatchGiCpu(patches, triangles);
    if (!expectedBounce.some(value => value > 0)) {
      throw new Error('real GLB fixture has no positive one-bounce patch radiance');
    }
    const expectedSurface = interpolateTerraPatchGiSurfaceSamplesCpu(
      samples, patches, expectedBounce, { radius: 5, minNormalDot: 0.5 }, triangles,
    );
    if (!expectedSurface.some(value => value > 0)) {
      throw new Error('real GLB fixture did not produce any supported surface interpolation');
    }

    solvePass = await createTerraPatchDiffuseGiGpuPass(device, patches.length, triangles.length);
    interpolationPass = await createTerraPatchGiInterpolationGpuPass(
      device, samples.length, patches.length, triangles.length, solvePass.outputBuffer,
    );
    solvePass.encode(patches, triangles);
    const interpolated = interpolationPass.encode(samples, patches, triangles, {
      radius: 5,
      minNormalDot: 0.5,
    });
    const outputBytes = samples.length * 16;
    const readback = makeBuffer(
      'GI surface interpolation GPU readback',
      solvePass.capacity.outputBufferBytes + outputBytes,
      GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    );
    const encoder = device.createCommandEncoder({ label: 'copy real GLB patch and surface GI results' });
    encoder.copyBufferToBuffer(
      solvePass.outputBuffer, 0, readback, 0, solvePass.capacity.outputBufferBytes,
    );
    encoder.copyBufferToBuffer(
      interpolated, 0, readback, solvePass.capacity.outputBufferBytes, outputBytes,
    );
    device.queue.submit([encoder.finish()]);
    const read = await readMapped(readback);
    const patchGpu = read.subarray(0, solvePass.capacity.outputBufferBytes / 4);
    const surfaceGpu = read.subarray(solvePass.capacity.outputBufferBytes / 4);
    let maxBounceError = 0;
    for (let patch = 0; patch < patches.length; patch += 1) {
      for (let channel = 0; channel < 3; channel += 1) {
        const error = Math.abs(patchGpu[patch * 4 + channel]! - expectedBounce[patch * 3 + channel]!);
        maxBounceError = Math.max(maxBounceError, error);
        if (error > Math.max(2e-5, Math.abs(expectedBounce[patch * 3 + channel]!) * 5e-4)) {
          throw new Error('patch solve GPU/CPU mismatch at ' + patch + '/' + channel + ': ' + error);
        }
      }
    }
    let maxSurfaceError = 0;
    for (let sample = 0; sample < samples.length; sample += 1) {
      for (let channel = 0; channel < 3; channel += 1) {
        const actual = surfaceGpu[sample * 4 + channel]!;
        const expected = expectedSurface[sample * 3 + channel]!;
        const error = Math.abs(actual - expected);
        maxSurfaceError = Math.max(maxSurfaceError, error);
        if (!Number.isFinite(actual) || error > Math.max(2e-5, Math.abs(expected) * 5e-4)) {
          throw new Error('surface interpolation GPU/CPU mismatch at ' + sample + '/' + channel +
            ': GPU=' + actual + ', CPU=' + expected + ', error=' + error);
        }
      }
      if (surfaceGpu[sample * 4 + 3] !== 1) {
        throw new Error('valid sample should write alpha=1 at index ' + sample);
      }
    }

    const noSourcePatches = patches.map(patch => ({ ...patch, radiance: [0, 0, 0] as const }));
    const zeroBounce = solveTerraDiffusePatchGiCpu(noSourcePatches, triangles);
    if (!zeroBounce.every(value => value === 0)) throw new Error('zero-source CPU bounce is not exact black');
    solvePass.encode(noSourcePatches, triangles);
    const zeroOutput = interpolationPass.encode(samples, noSourcePatches, triangles, {
      radius: 5,
      minNormalDot: 0.5,
    });
    const zeroReadback = makeBuffer(
      'zero-source surface interpolation readback',
      outputBytes,
      GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    );
    const zeroEncoder = device.createCommandEncoder({ label: 'copy zero-source surface GI output' });
    zeroEncoder.copyBufferToBuffer(zeroOutput, 0, zeroReadback, 0, outputBytes);
    device.queue.submit([zeroEncoder.finish()]);
    const zeroSurfaceGpu = await readMapped(zeroReadback);
    if (!zeroSurfaceGpu.every((value, index) => index % 4 === 3 ? value === 1 : value === 0)) {
      throw new Error('no-source GPU interpolation must be exact black with valid alpha');
    }

    const edgePatches: TerraDiffusePatch[] = [
      { center: [0.5, 0, 0], area: 1, normal: [0, 0, 1], albedo: [1, 1, 1], radiance: [0, 0, 0] },
      { center: [1, 0, 0], area: 1, normal: [0, 0, 1], albedo: [1, 1, 1], radiance: [0, 0, 0] },
    ];
    const edgeSample = [{ position: [1e-8, 0, 0] as const, normal: [0, 0, 1] as const }];
    const edgeInput = makeBuffer(
      'Float32 radius-boundary patch radiance',
      edgePatches.length * 16,
      GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    );
    device.queue.writeBuffer(edgeInput, 0, new Float32Array([
      1, 1, 1, 1,
      10_000, 10_000, 10_000, 1,
    ]));
    edgePass = await createTerraPatchGiInterpolationGpuPass(
      device, 1, edgePatches.length, 0, edgeInput,
    );
    const edgeOutput = edgePass.encode(edgeSample, edgePatches, [], { radius: 1, minNormalDot: 0 });
    const edgeReadback = makeBuffer(
      'Float32 radius-boundary readback',
      16,
      GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    );
    const edgeEncoder = device.createCommandEncoder({ label: 'read Float32 radius-boundary result' });
    edgeEncoder.copyBufferToBuffer(edgeOutput, 0, edgeReadback, 0, 16);
    device.queue.submit([edgeEncoder.finish()]);
    const edgeGpu = await readMapped(edgeReadback);
    const edgeCpu = interpolateTerraPatchGiSurfaceSamplesCpu(
      edgeSample, edgePatches, new Float32Array([1, 1, 1, 10_000, 10_000, 10_000]),
      { radius: 1, minNormalDot: 0 },
    );
    if (edgeGpu[0] !== 1 || edgeCpu[0] !== 1) {
      throw new Error('CPU and GPU Float32 arithmetic must place the far patch exactly on the radius=1 zero-weight edge');
    }

    if (errors.length) throw new Error('uncaptured WebGPU errors: ' + errors.join('; '));
    return [
      'PASS: parsed emissive GLB → bounded patch solver output → world-space surface interpolation.',
      'Scene has ' + patches.length + ' receiver/emitter patches, ' + triangles.length + ' opaque blockers and ' + samples.length + ' test samples.',
      'Max patch GPU/CPU error=' + maxBounceError.toExponential(3) +
        '; max interpolated sample GPU/CPU error=' + maxSurfaceError.toExponential(3),
      'Replaying the same GLB geometry with zero outgoing radiance produces exact black at every sample. The pass does not add ambient light.',
      'Float32 radius-edge probe (query x=1e-8, radius=1, high-radiance far patch): CPU and GPU both return 1 after f32 distance arithmetic.',
      'Prototype limitations: at most 128 samples, 128 patches, 256 blockers; caller supplies surface samples and one-bounce patch RGB; weights are compact distance, normal agreement and segment visibility. It does not reconstruct per-fragment material/UV shading and makes no quality or speed claim.',
    ].join('\n');
  } finally {
    device.removeEventListener('uncapturederror', onError);
    edgePass?.dispose();
    interpolationPass?.dispose();
    solvePass?.dispose();
    for (const buffer of owned) { try { buffer.destroy(); } catch { /* cleanup after loss */ } }
    try { device.destroy(); } catch { /* cleanup after loss */ }
  }
}

const status = document.querySelector<HTMLElement>('#status');
if (!status) throw new Error('Missing #status');
void runTerraPatchGiInterpolationGpuFixture().then((message) => {
  status.textContent = message;
  status.dataset.state = 'pass';
}).catch((error: unknown) => {
  status.textContent = 'FAIL · ' + (error instanceof Error ? error.message : String(error));
  status.dataset.state = 'fail';
});
