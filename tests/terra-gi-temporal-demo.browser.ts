import {
  accumulateTerraTemporalRadiance,
  type TerraTemporalRadianceFrame,
} from '../src/terra/gi/temporal/gi-temporal-accumulation.ts';
import { createTerraTemporalHistoryGpu } from '../src/terra/gi/temporal/gi-temporal-history-gpu.ts';
import { createTerraPatchDiffuseGiGpuPass } from '../src/terra/gi/patch/patch-diffuse-gi-gpu.ts';
import {
  solveTerraDiffusePatchGiCpu,
  type TerraDiffusePatch,
  type TerraGiTriangle,
} from '../src/terra/gi/patch/patch-diffuse-gi.ts';
import {
  PATCH_GI_VISUAL_BASE_PATCHES,
  PATCH_GI_VISUAL_BLOCKERS,
  makePatchGiVisualFramePatchesForSource,
  type PatchGiVisualLightSource,
} from './support/terra/fixtures/patch-diffuse-gi-visual-scene.ts';

const STORAGE = 0x80;
const COPY_SRC = 0x04;
const COPY_DST = 0x08;
const MAP_READ = 0x01;
const OPTIONS = Object.freeze({
  historyWeight: 0.88,
  depthThreshold: 0.025,
  normalDotThreshold: 0.85,
  neighborhoodClampExpansion: 0.6,
});
const FRAME_LIGHTS: readonly (readonly [number, number, number])[] = [
  [-0.2, 0, 0.68],
  [0.25, 0, 0.8],
  [0.45, 0, 0.98],
  [0.1, 0, 1.04],
  [-0.28, 0, 0.86],
  [-0.12, 0, 0.62],
  [0.32, 0, 0.72],
  [-0.36, 0, 0.94],
];
const FRAME_COUNT = FRAME_LIGHTS.length;
const TOLERANCE = 4e-4;
const pixelCount = PATCH_GI_VISUAL_BASE_PATCHES.length;

function writeFloats(device: GPUDevice, buffer: GPUBuffer, values: Float32Array): void {
  const bytes = new Uint8Array(new ArrayBuffer(values.byteLength));
  bytes.set(new Uint8Array(values.buffer, values.byteOffset, values.byteLength));
  device.queue.writeBuffer(buffer, 0, bytes);
}

function identityUv(): Float32Array {
  const uv = new Float32Array(pixelCount * 2);
  for (let index = 0; index < pixelCount; index += 1) {
    uv[index * 2] = (index + 0.5) / pixelCount;
    uv[index * 2 + 1] = 0.5;
  }
  return uv;
}

function makeGeometryInputs(device: GPUDevice): {
  readonly depth: GPUBuffer;
  readonly normals: GPUBuffer;
  readonly historyUv: GPUBuffer;
  readonly cpuDepth: Float32Array;
  readonly cpuNormals: Float32Array;
} {
  const depthBuffer = device.createBuffer({
    label: 'GI temporal demo patch depth',
    size: pixelCount * 4,
    usage: STORAGE | COPY_SRC | COPY_DST,
  });
  const normalsBuffer = device.createBuffer({
    label: 'GI temporal demo padded patch normals',
    size: pixelCount * 16,
    usage: STORAGE | COPY_SRC | COPY_DST,
  });
  const uvBuffer = device.createBuffer({
    label: 'GI temporal demo identity patch reprojection',
    size: pixelCount * 8,
    usage: STORAGE | COPY_DST,
  });
  const depth = new Float32Array(pixelCount);
  const normals = new Float32Array(pixelCount * 3);
  const padded = new Float32Array(pixelCount * 4);
  for (let index = 0; index < pixelCount; index += 1) {
    const patch = PATCH_GI_VISUAL_BASE_PATCHES[index]!;
    depth[index] = Math.max(0, Math.min(1, (patch.center[2] + 2) / 4));
    normals.set(patch.normal, index * 3);
    padded.set([patch.normal[0], patch.normal[1], patch.normal[2], 0], index * 4);
  }
  writeFloats(device, depthBuffer, depth);
  writeFloats(device, normalsBuffer, padded);
  writeFloats(device, uvBuffer, identityUv());
  return { depth: depthBuffer, normals: normalsBuffer, historyUv: uvBuffer, cpuDepth: depth, cpuNormals: normals };
}

function patchesForSource(
  source: PatchGiVisualLightSource,
  position: readonly [number, number, number],
  blockers: readonly TerraGiTriangle[],
): TerraDiffusePatch[] {
  return makePatchGiVisualFramePatchesForSource(
    source,
    position[0],
    position[2],
    blockers.length > 0,
  );
}

function indirectFrame(rgb: Float32Array, geometry: ReturnType<typeof makeGeometryInputs>): TerraTemporalRadianceFrame {
  const radiance = new Float32Array(pixelCount * 4);
  for (let pixel = 0; pixel < pixelCount; pixel += 1) {
    radiance.set([rgb[pixel * 3]!, rgb[pixel * 3 + 1]!, rgb[pixel * 3 + 2]!, 1], pixel * 4);
  }
  return {
    width: pixelCount,
    height: 1,
    radiance,
    depth: geometry.cpuDepth,
    normals: geometry.cpuNormals,
  };
}

async function readFinal(device: GPUDevice, output: GPUBuffer): Promise<Float32Array> {
  const readback = device.createBuffer({
    label: 'single setup readback for GI temporal integration',
    size: pixelCount * 16,
    usage: COPY_DST | MAP_READ,
  });
  try {
    const encoder = device.createCommandEncoder({ label: 'GI temporal final setup readback' });
    encoder.copyBufferToBuffer(output, 0, readback, 0, pixelCount * 16);
    device.queue.submit([encoder.finish()]);
    await readback.mapAsync(GPUMapMode.READ);
    return new Float32Array(readback.getMappedRange().slice(0));
  } finally {
    if (readback.mapState === 'mapped') readback.unmap();
    readback.destroy();
  }
}

export async function runTerraGiTemporalDemoFixture(
  reportProgress: (phase: string) => void = () => {},
): Promise<string> {
  if (!navigator.gpu) throw new Error('WebGPU is unavailable');
  reportProgress('Requesting adapter and device…');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('No WebGPU adapter is available');
  const device = await adapter.requestDevice();
  let giPass: Awaited<ReturnType<typeof createTerraPatchDiffuseGiGpuPass>> | undefined;
  let history: Awaited<ReturnType<typeof createTerraTemporalHistoryGpu>> | undefined;
  let currentDepth: GPUBuffer | undefined;
  let currentNormals: GPUBuffer | undefined;
  let historyUv: GPUBuffer | undefined;
  let lastOutput: GPUBuffer | undefined;
  try {
    reportProgress('Creating GPU one-bounce and temporal passes…');
    giPass = await createTerraPatchDiffuseGiGpuPass(device, pixelCount, PATCH_GI_VISUAL_BLOCKERS.length);
    const geometry = makeGeometryInputs(device);
    currentDepth = geometry.depth;
    currentNormals = geometry.normals;
    historyUv = geometry.historyUv;
    history = await createTerraTemporalHistoryGpu(device, {
      width: pixelCount,
      height: 1,
      buffers: {
        currentRadiance: giPass.outputBuffer,
        currentDepth,
        currentNormals,
        historyUv,
      },
      options: OPTIONS,
    });

    let historyEnabled = true;
    let historyBefore = true;
    let blockerBefore = true;
    let sourceBefore: PatchGiVisualLightSource = 'point';
    let cpuHistory: TerraTemporalRadianceFrame | undefined;
    let previousDirect: Float32Array | undefined;
    let directionalBeforeBlockerChange: Float32Array | undefined;
    let cpuFinal: TerraTemporalRadianceFrame | undefined;
    for (let frameIndex = 0; frameIndex < FRAME_COUNT; frameIndex += 1) {
      historyEnabled = frameIndex < 2 || frameIndex >= 4;
      const blockerEnabled = frameIndex < 6;
      const source: PatchGiVisualLightSource = frameIndex < 4 ? 'point' : 'directional';
      if (historyEnabled !== historyBefore || blockerEnabled !== blockerBefore || source !== sourceBefore) {
        history.reset();
        cpuHistory = undefined;
        historyBefore = historyEnabled;
        blockerBefore = blockerEnabled;
        sourceBefore = source;
      }
      const activeTriangles = blockerEnabled ? PATCH_GI_VISUAL_BLOCKERS : [];
      const patches = patchesForSource(source, FRAME_LIGHTS[frameIndex]!, activeTriangles);
      if (frameIndex === 0) previousDirect = Float32Array.from(patches.flatMap((patch) => [...patch.radiance]));
      if (frameIndex === 1) {
        const currentDirect = patches.flatMap((patch) => [...patch.radiance]);
        const movedLightDelta = currentDirect.reduce((max, value, index) =>
          Math.max(max, Math.abs(value - previousDirect![index]!)), 0);
        if (movedLightDelta < 1e-4) throw new Error('moving point light did not change direct surface radiance');
      }
      if (frameIndex === 4 && !patches[2]!.radiance.some((channel) => channel > 0)) {
        throw new Error('directional source failed to light the side-facing patch');
      }
      if (frameIndex === 5) {
        directionalBeforeBlockerChange = Float32Array.from(patches.flatMap((patch) => [...patch.radiance]));
      }
      if (frameIndex === 6) {
        const currentDirect = patches.flatMap((patch) => [...patch.radiance]);
        const blockerDelta = currentDirect.reduce((max, value, index) =>
          Math.max(max, Math.abs(value - directionalBeforeBlockerChange![index]!)), 0);
        if (blockerDelta < 1e-4) throw new Error('directional blocker toggle did not change direct radiance');
      }
      const gpuCurrent = giPass.encode(patches, activeTriangles);
      const cpuCurrentRgb = solveTerraDiffusePatchGiCpu(patches, activeTriangles);
      const current = indirectFrame(cpuCurrentRgb, geometry);
      lastOutput = history.submitFrame(historyEnabled
        ? OPTIONS
        : { ...OPTIONS, historyWeight: 0 });
      const accumulated = accumulateTerraTemporalRadiance({ current, history: cpuHistory }, historyEnabled
        ? OPTIONS
        : { ...OPTIONS, historyWeight: 0 });
      cpuHistory = { ...current, radiance: accumulated.radiance };
      cpuFinal = cpuHistory;
      if (gpuCurrent !== giPass.outputBuffer) throw new Error('GI pass output buffer identity changed unexpectedly');
      reportProgress('Queued light sample ' + (frameIndex + 1) + ' of ' + FRAME_COUNT +
        ' · temporal history ' + (historyEnabled ? 'ON' : 'OFF'));
    }

    reportProgress('Comparing one final GPU readback with the CPU light/GI/history reference…');
    const gpu = await readFinal(device, lastOutput!);
    const expected = cpuFinal!.radiance;
    let maximumError = 0;
    for (let index = 0; index < gpu.length; index += 1) {
      const delta = Math.abs(gpu[index]! - expected[index]!);
      maximumError = Math.max(maximumError, delta);
      if (!Number.isFinite(gpu[index]!) || delta > TOLERANCE * Math.max(1, Math.abs(expected[index]!))) {
        throw new Error('GI/history GPU/CPU mismatch component ' + index + ': gpu=' + gpu[index] +
          ', cpu=' + expected[index] + ', delta=' + delta);
      }
    }
    return 'PASS: 4 point and 4 directional CPU direct-light samples; history toggled ON/OFF/ON; source and blocker changes reset history; ' +
      'GPU one-bounce patch GI → GPU-resident ping-pong → one final readback; max CPU/GPU delta=' +
      maximumError.toExponential(3) + '. Patch-space prototype, not screen-space denoising.';
  } finally {
    try { await history?.dispose(); } finally {
      try { giPass?.dispose(); } finally {
        for (const buffer of [currentDepth, currentNormals, historyUv]) {
          try { buffer?.destroy(); } catch { /* device loss cleanup */ }
        }
        try { device.destroy(); } catch { /* device loss cleanup */ }
      }
    }
  }
}
