import { parseGLB } from '../src/terra/gltf/glb.ts';
import { parseStaticSceneGLB, type StaticSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';
import { createViewerCsmOffCameraCasterSampleGlb } from './support/terra/viewer/viewer-csm-off-camera-sample.ts';
import { createTerraPatchGiGlbSceneController } from '../src/terra/gi/patch/patch-gi-glb-controller.ts';
import type { TerraPatchGiSurfaceSample } from '../src/terra/gi/patch/patch-diffuse-gi-interpolation.ts';
import {
  createTerraPatchGiGlbGpuFrameCoordinator,
  type TerraPatchGiGlbGpuFrame,
} from '../src/terra/gi/patch/patch-gi-glb-gpu-frame-coordinator.ts';
import { prepareViewerPatchGiSceneWithColor0 } from '../src/terra/viewer/viewer-patch-gi-color0.ts';

type ColorVariant = 'uniform-white' | 'uniform-half' | 'varying-half-mean';

interface GltfDocumentForColor0 {
  meshes: Array<{ primitives: Array<{ attributes: Record<string, number> }> }>;
  accessors: Array<{ count?: number; [key: string]: unknown }>;
  bufferViews: Array<Record<string, unknown>>;
  buffers: Array<{ byteLength: number; [key: string]: unknown }>;
}

function rebuildGlb(document: Record<string, unknown>, bin: Uint8Array): Uint8Array {
  const json = new TextEncoder().encode(JSON.stringify(document));
  const jsonLength = Math.ceil(json.length / 4) * 4;
  const binLength = Math.ceil(bin.length / 4) * 4;
  const result = new Uint8Array(12 + 8 + jsonLength + 8 + binLength);
  const header = new DataView(result.buffer);
  header.setUint32(0, 0x46546c67, true);
  header.setUint32(4, 2, true);
  header.setUint32(8, result.length, true);
  header.setUint32(12, jsonLength, true);
  header.setUint32(16, 0x4e4f534a, true);
  result.fill(0x20, 20, 20 + jsonLength);
  result.set(json, 20);
  const binOffset = 20 + jsonLength;
  header.setUint32(binOffset, binLength, true);
  header.setUint32(binOffset + 4, 0x004e4942, true);
  result.set(bin, binOffset + 8);
  return result;
}

function appendColor0Glb(variant: ColorVariant): Uint8Array {
  const parsed = parseGLB(createViewerCsmOffCameraCasterSampleGlb());
  if (!parsed.bin) throw new Error('generated sample must contain a BIN chunk');
  const document = structuredClone(parsed.json) as GltfDocumentForColor0 & Record<string, unknown>;
  const primitive = document.meshes[0]?.primitives[0];
  if (!primitive) throw new Error('generated GLB is missing its receiver primitive');
  const positionAccessorIndex = primitive.attributes.POSITION;
  const positionAccessor = document.accessors[positionAccessorIndex];
  const count = positionAccessor?.count;
  if (!Number.isSafeInteger(count) || count !== 4) {
    throw new Error('generated receiver must have four POSITION vertices');
  }

  const colors: readonly (readonly [number, number, number])[] = variant === 'uniform-white'
    ? [[1, 1, 1], [1, 1, 1], [1, 1, 1], [1, 1, 1]]
    : variant === 'uniform-half'
      ? [[0.5, 0.5, 0.5], [0.5, 0.5, 0.5], [0.5, 0.5, 0.5], [0.5, 0.5, 0.5]]
      // The receiver triangles are (0,2,1) and (0,3,2). Both have exact
      // linear RGB mean 0.5 despite different per-vertex colors.
      : [[0, 0, 0], [0.5, 0.5, 0.5], [1, 1, 1], [0.5, 0.5, 0.5]];
  const byteOffset = (parsed.bin.byteLength + 3) & ~3;
  const colorBytes = new Uint8Array(colors.length * 3 * 4);
  const colorView = new DataView(colorBytes.buffer);
  colors.forEach((rgb, vertex) => rgb.forEach((value, channel) => {
    colorView.setFloat32((vertex * 3 + channel) * 4, value, true);
  }));
  const bin = new Uint8Array(byteOffset + colorBytes.byteLength);
  bin.set(parsed.bin);
  bin.set(colorBytes, byteOffset);
  const bufferViewIndex = document.bufferViews.length;
  document.bufferViews.push({
    buffer: 0,
    byteOffset,
    byteLength: colorBytes.byteLength,
    target: 34962,
  });
  const accessorIndex = document.accessors.length;
  document.accessors.push({
    bufferView: bufferViewIndex,
    componentType: 5126,
    count,
    type: 'VEC3',
  });
  primitive.attributes.COLOR_0 = accessorIndex;
  document.buffers[0]!.byteLength = bin.byteLength;
  return rebuildGlb(document, bin);
}

function prepareColorScene(variant: ColorVariant) {
  const parsed = parseStaticSceneGLB(appendColor0Glb(variant));
  return prepareViewerPatchGiSceneWithColor0(parsed);
}

const pointLights = [{
  kind: 'point' as const,
  light: {
    position: [0, 8, 2] as const,
    intensity: [100, 100, 100] as const,
  },
}];

function samplesFor(plan: ReturnType<typeof prepareColorScene>): TerraPatchGiSurfaceSample[] {
  return plan.giScene.patches.map(patch => ({
    position: [
      Math.fround(patch.center[0] + patch.normal[0] * 0.05),
      Math.fround(patch.center[1] + patch.normal[1] * 0.05),
      Math.fround(patch.center[2] + patch.normal[2] * 0.05),
    ],
    normal: patch.normal,
  }));
}

async function readSurface(device: GPUDevice, frame: TerraPatchGiGlbGpuFrame): Promise<Float32Array> {
  const bytes = frame.surfaceSampleCount * 16;
  const buffer = device.createBuffer({
    label: 'COLOR_0 GI fixture readback',
    size: bytes,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  try {
    const encoder = device.createCommandEncoder({ label: 'COLOR_0 GI fixture readback encoder' });
    encoder.copyBufferToBuffer(frame.surfaceRadianceBuffer, 0, buffer, 0, bytes);
    device.queue.submit([encoder.finish()]);
    await buffer.mapAsync(GPUMapMode.READ);
    const copy = new Float32Array(buffer.getMappedRange().slice(0));
    buffer.unmap();
    return copy;
  } finally {
    try { buffer.destroy(); } catch { /* device may be lost */ }
  }
}

function compare(actual: Float32Array, expected: Float32Array, label: string): number {
  let maxError = 0;
  for (let index = 0; index < expected.length / 3; index += 1) {
    for (let channel = 0; channel < 3; channel += 1) {
      const gpu = actual[index * 4 + channel]!;
      const cpu = expected[index * 3 + channel]!;
      const error = Math.abs(gpu - cpu);
      maxError = Math.max(maxError, error);
      if (!Number.isFinite(gpu) || error > Math.max(3e-4, Math.abs(cpu) * 1.2e-3)) {
        throw new Error(label + ' GPU/CPU mismatch at sample ' + index + ', channel ' + channel +
          ': GPU=' + gpu + ', CPU=' + cpu + ', absError=' + error);
      }
    }
    if (actual[index * 4 + 3] !== 1) {
      throw new Error(label + ' expected valid output alpha at sample ' + index);
    }
  }
  return maxError;
}

function assertNear(a: number, b: number, tolerance: number, label: string): void {
  if (!Number.isFinite(a) || !Number.isFinite(b) || Math.abs(a - b) > tolerance) {
    throw new Error(label + ': ' + a + ' vs ' + b + ' (tolerance ' + tolerance + ')');
  }
}

function sumRgb(values: Float32Array): number {
  let sum = 0;
  for (let index = 0; index < values.length / 4; index += 1) {
    sum += values[index * 4]! + values[index * 4 + 1]! + values[index * 4 + 2]!;
  }
  return sum;
}

export async function runTerraPatchGiColor0GpuFixture(): Promise<string> {
  if (!navigator.gpu) throw new Error('WebGPU is unavailable');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('No WebGPU adapter is available');
  const device = await adapter.requestDevice();
  const uncaptured: string[] = [];
  const onError = (event: Event) => uncaptured.push((event as GPUUncapturedErrorEvent).error.message);
  device.addEventListener('uncapturederror', onError);

  const options = {
    patchCapacity: 16,
    blockerCapacity: 32,
    surfaceSampleCapacity: 16,
    historyWeight: 0,
    samplesPerReceiver: 0,
    spatialFilter: { radius: 1, minNormalDot: 0.5 },
    surfaceInterpolation: { radius: 0.2, minNormalDot: 0.5 },
  };
  let coordinator: Awaited<ReturnType<typeof createTerraPatchGiGlbGpuFrameCoordinator>> | undefined;
  const cpuControllers: ReturnType<typeof createTerraPatchGiGlbSceneController>[] = [];
  try {
    coordinator = await createTerraPatchGiGlbGpuFrameCoordinator(device, options);
    const activeCoordinator = coordinator;
    const whitePlan = prepareColorScene('uniform-white');
    const halfPlan = prepareColorScene('uniform-half');
    const varyingPlan = prepareColorScene('varying-half-mean');
    const plans = [
      ['uniform-white', whitePlan],
      ['uniform-half', halfPlan],
      ['varying-half-mean', varyingPlan],
    ] as const;

    for (const [label, plan] of plans) {
      if (plan.color0TriangleCount !== 2 || plan.giScene.patches.length !== 14 ||
          plan.giScene.blockerTriangles.length !== 14) {
        throw new Error(label + ' must preserve 2 colored receiver triangles and all 14 selected patches/blockers');
      }
      if (plan.preparedScene.primitives.length !== 14) {
        throw new Error(label + ' must produce exactly one aligned GI primitive per selected triangle');
      }
    }
    for (let index = 0; index < 2; index += 1) {
      for (let channel = 0; channel < 3; channel += 1) {
        assertNear(
          halfPlan.giScene.patches[index]!.albedo[channel]!,
          varyingPlan.giScene.patches[index]!.albedo[channel]!,
          2e-6,
          'linear COLOR_0 triangle mean must match on receiver triangle ' + index,
        );
      }
    }

    const run = async (label: string, plan: typeof whitePlan) => {
      const samples = samplesFor(plan);
      const cpu = createTerraPatchGiGlbSceneController({
        historyWeight: 0,
        spatialFilter: options.spatialFilter,
        surfaceInterpolation: options.surfaceInterpolation,
      });
      cpuControllers.push(cpu);
      const cpuFrame = cpu.evaluate(plan.preparedScene, samples, { directLights: pointLights });
      const gpuFrame = await activeCoordinator.submitFrame(plan.preparedScene, samples, { directLights: pointLights });
      if (gpuFrame.patchCount !== plan.giScene.patches.length ||
          gpuFrame.surfaceSampleCount !== samples.length || gpuFrame.usedTemporalHistory) {
        throw new Error(label + ' coordinator snapshot/count mismatch');
      }
      const actual = await readSurface(device, gpuFrame);
      return {
        cpu: cpuFrame.surfaceIndirectRadiance,
        actual,
        maxError: compare(actual, cpuFrame.surfaceIndirectRadiance, label),
      };
    };

    const white = await run('uniform white COLOR_0', whitePlan);
    const half = await run('uniform half COLOR_0', halfPlan);
    const varying = await run('varying COLOR_0 with half linear triangle means', varyingPlan);
    if (!white.cpu.some(value => value > 0) || !white.actual.some((value, index) => index % 4 !== 3 && value > 0)) {
      throw new Error('point-light GLB must produce nonzero indirect output before color comparisons');
    }
    if (!(sumRgb(half.actual) < sumRgb(white.actual))) {
      throw new Error('halving linear receiver COLOR_0 should reduce total one-bounce indirect output');
    }
    for (let sample = 0; sample < halfPlan.giScene.patches.length; sample += 1) {
      for (let channel = 0; channel < 3; channel += 1) {
        assertNear(
          half.actual[sample * 4 + channel]!,
          varying.actual[sample * 4 + channel]!,
          Math.max(3e-4, Math.abs(half.actual[sample * 4 + channel]!) * 1.2e-3),
          'uniform-half and varying-half-mean GPU radiance sample ' + sample + ', channel ' + channel,
        );
      }
    }
    if (uncaptured.length) throw new Error('uncaptured WebGPU errors: ' + uncaptured.join('; '));
    return [
      'PASS: generated GLB COLOR_0 → linear per-triangle mean → one-bounce GI → GPU surface readback.',
      'Cases: uniform white, uniform 0.5, and heterogeneous vertex colors with the same 0.5 linear mean on both receiver triangles.',
      'Selected-scene result: 14 OPAQUE triangles/patches, 14 blocker triangles, 14 surface queries; 2 receiver triangles carry COLOR_0.',
      'GPU/CPU maximum absolute error: ' + [white.maxError, half.maxError, varying.maxError].map(value => value.toExponential(3)).join(', '),
      'Linear energy check: half-color total indirect output is below white; varying color matches its exact triangle mean.',
      'Limits: generated texture-free static sample; 128-patch/256-blocker/128-query coordinator contract, this case allocates capacities 16/32/16 and no diagnostic ring.',
      'This is a compute/readback correctness fixture, not a renderer integration or visual-quality/performance claim. It does not cover texture/UV colors, MASK/BLEND transport, or specular GI.',
    ].join('\n');
  } finally {
    for (const cpu of cpuControllers) cpu.dispose();
    try {
      await coordinator?.dispose();
    } finally {
      device.removeEventListener('uncapturederror', onError);
      try { device.destroy(); } catch { /* cleanup */ }
    }
  }
}

const status = document.querySelector<HTMLElement>('#status');
if (!status) throw new Error('Missing #status');
void runTerraPatchGiColor0GpuFixture().then(message => {
  status.textContent = message;
  status.dataset.state = 'pass';
}).catch((error: unknown) => {
  status.textContent = 'FAIL · ' + (error instanceof Error ? error.message : String(error));
  status.dataset.state = 'fail';
});
