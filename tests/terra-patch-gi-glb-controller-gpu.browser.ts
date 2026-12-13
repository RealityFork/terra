import { parseStaticSceneGLB, type StaticSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';
import { createViewerPatchGiEmissiveSampleGlb } from './support/terra/viewer/viewer-patch-gi-emissive-sample.ts';
import {
  createTerraPatchGiGlbSceneController,
  type TerraPatchGiSurfaceSample,
} from '../src/terra/gi/patch/patch-gi-glb-controller.ts';
import { createTerraPatchDiffuseGiGpuPass } from '../src/terra/gi/patch/patch-diffuse-gi-gpu.ts';
import { prepareViewerPatchGiScene } from '../src/terra/viewer/viewer-patch-gi-scene-adapter.ts';
import type { TerraDiffusePatch } from '../src/terra/gi/patch/patch-diffuse-gi.ts';
import { createTerraTemporalGpuPass, type TerraTemporalGpuPass } from '../src/terra/gi/temporal/gi-temporal-accumulation-gpu.ts';
import { createTerraPatchGiSpatialGpuPass } from '../src/terra/gi/patch/patch-diffuse-gi-spatial-filter-gpu.ts';
import { createTerraPatchGiInterpolationGpuPass } from '../src/terra/gi/patch/patch-diffuse-gi-interpolation-gpu.ts';

function bytesOf(values: Float32Array): Uint8Array<ArrayBuffer> {
  const bytes = new Uint8Array(new ArrayBuffer(values.byteLength));
  bytes.set(new Uint8Array(values.buffer, values.byteOffset, values.byteLength));
  return bytes;
}

async function readMapped(buffer: GPUBuffer): Promise<Float32Array> {
  await buffer.mapAsync(GPUMapMode.READ);
  const values = new Float32Array(buffer.getMappedRange().slice(0));
  buffer.unmap();
  return values;
}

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

export async function runTerraPatchGiGlbControllerGpuFixture(): Promise<string> {
  if (!navigator.gpu) throw new Error('WebGPU is unavailable');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('No WebGPU adapter is available');
  const device = await adapter.requestDevice();
  const uncaptured: string[] = [];
  const onError = (event: Event) => uncaptured.push((event as GPUUncapturedErrorEvent).error.message);
  device.addEventListener('uncapturederror', onError);
  const owned: GPUBuffer[] = [];
  let solvePass: Awaited<ReturnType<typeof createTerraPatchDiffuseGiGpuPass>> | undefined;
  let temporalPass: TerraTemporalGpuPass | undefined;
  let spatialPass: Awaited<ReturnType<typeof createTerraPatchGiSpatialGpuPass>> | undefined;
  let interpolationPass: Awaited<ReturnType<typeof createTerraPatchGiInterpolationGpuPass>> | undefined;
  const controller = createTerraPatchGiGlbSceneController({
    historyWeight: 0.65,
    spatialFilter: { radius: 5, minNormalDot: -0.25 },
    surfaceInterpolation: { radius: 5, minNormalDot: -0.25 },
  });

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
    const directLights = [
      { kind: 'point' as const, light: { position: [0, 0, 0] as const, intensity: [8, 6, 4] as const } },
      { kind: 'directional' as const, light: { directionToLight: [0, 1, 0] as const, irradiance: [1.5, 1, 0.5] as const } },
    ];
    const sampleSource = prepareViewerPatchGiScene(parsed, { directLights });
    const samples = fixtureSamples(sampleSource.patches);
    const first = controller.evaluate(parsed, samples, { directLights });
    if (first.patchCount < 2 || first.patchCount > 128 || first.blockerCount > 256) {
      throw new Error('parsed GLB did not produce a supported bounded patch scene');
    }

    const patchCount = first.patchCount;
    const blockerCount = first.blockerCount;
    const rgbaBytes = patchCount * 16;
    solvePass = await createTerraPatchDiffuseGiGpuPass(device, patchCount, blockerCount);
    const currentDepth = makeBuffer('scene controller current depth', patchCount * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
    const currentNormals = makeBuffer('scene controller current normals', rgbaBytes, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
    const historyRadiance = makeBuffer('scene controller history radiance', rgbaBytes, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
    const historyDepth = makeBuffer('scene controller history depth', patchCount * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
    const historyNormals = makeBuffer('scene controller history normals', rgbaBytes, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
    const historyUv = makeBuffer('scene controller history UV', patchCount * 8, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
    const surfaceBytes = samples.length * 16;
    const readback = makeBuffer(
      'scene controller surface readback', surfaceBytes, GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    );

    temporalPass = await createTerraTemporalGpuPass(device, {
      width: patchCount,
      height: 1,
      historyWidth: patchCount,
      historyHeight: 1,
      buffers: {
        currentRadiance: solvePass.outputBuffer,
        currentDepth,
        currentNormals,
        historyRadiance,
        historyDepth,
        historyNormals,
        historyUv,
      },
      options: {
        historyWeight: 0.65,
        depthThreshold: 0,
        normalDotThreshold: 0.999,
        neighborhoodClampExpansion: 1e4,
      },
      historyValid: false,
    });
    spatialPass = await createTerraPatchGiSpatialGpuPass(
      device, patchCount, blockerCount, temporalPass.outputBuffer,
    );
    interpolationPass = await createTerraPatchGiInterpolationGpuPass(
      device, samples.length, patchCount, blockerCount, spatialPass.outputBuffer,
    );

    const depthData = new Float32Array(patchCount);
    const normalData = new Float32Array(patchCount * 4);
    const uvData = new Float32Array(patchCount * 2);
    for (let patch = 0; patch < patchCount; patch += 1) {
      const normal = first.patches[patch]!.normal;
      normalData.set([normal[0], normal[1], normal[2], 0], patch * 4);
      uvData.set([(patch + 0.5) / patchCount, 0.5], patch * 2);
    }
    device.queue.writeBuffer(currentDepth, 0, bytesOf(depthData));
    device.queue.writeBuffer(historyDepth, 0, bytesOf(depthData));
    device.queue.writeBuffer(currentNormals, 0, bytesOf(normalData));
    device.queue.writeBuffer(historyNormals, 0, bytesOf(normalData));
    device.queue.writeBuffer(historyUv, 0, bytesOf(uvData));

    const runGpuFrame = async (
      frame: ReturnType<typeof controller.evaluate>,
      historyValid: boolean,
      label: string,
    ): Promise<Float32Array> => {
      solvePass!.encode(frame.patches, frame.blockerTriangles);
      temporalPass!.update({
        historyWeight: 0.65,
        depthThreshold: 0,
        normalDotThreshold: 0.999,
        neighborhoodClampExpansion: 1e4,
      }, historyValid);
      const temporalEncoder = device.createCommandEncoder({ label: label + ' temporal pass' });
      temporalPass!.encode(temporalEncoder);
      temporalEncoder.copyBufferToBuffer(temporalPass!.outputBuffer, 0, historyRadiance, 0, rgbaBytes);
      device.queue.submit([temporalEncoder.finish()]);
      spatialPass!.encode(frame.patches, frame.blockerTriangles, { radius: 5, minNormalDot: -0.25 });
      const output = interpolationPass!.encode(
        samples, frame.patches, frame.blockerTriangles, { radius: 5, minNormalDot: -0.25 },
      );
      const copy = device.createCommandEncoder({ label: label + ' surface readback' });
      copy.copyBufferToBuffer(output, 0, readback, 0, surfaceBytes);
      device.queue.submit([copy.finish()]);
      return readMapped(readback);
    };

    if (first.directLights.length !== 2 || !Object.isFrozen(first.directLights)) {
      throw new Error('controller did not expose its immutable mixed direct-light snapshot');
    }
    const firstGpu = await runGpuFrame(first, first.usedTemporalHistory, 'emissive + point + directional direct');
    if (!(first.surfaceIndirectRadiance.some(value => value > 0))) {
      throw new Error('controller fixture must include a nonzero real-GLB surface sample');
    }
    let maxError = 0;
    for (let sample = 0; sample < samples.length; sample += 1) {
      for (let channel = 0; channel < 3; channel += 1) {
        const actual = firstGpu[sample * 4 + channel]!;
        const expected = first.surfaceIndirectRadiance[sample * 3 + channel]!;
        const error = Math.abs(actual - expected);
        maxError = Math.max(maxError, error);
        if (!Number.isFinite(actual) || error > Math.max(2e-4, Math.abs(expected) * 8e-4)) {
          throw new Error('integrated surface GI GPU/CPU mismatch at ' + sample + '/' + channel +
            ': GPU=' + actual + ', CPU=' + expected + ', error=' + error);
        }
      }
      if (firstGpu[sample * 4 + 3] !== 1) {
        throw new Error('surface interpolation should mark sample ' + sample + ' valid');
      }
    }

    const changedSecond = controller.evaluate(parsed, samples, {
      directLights: [directLights[0]!, {
        kind: 'directional',
        light: { directionToLight: [0, 1, 0], irradiance: [3, 1, 0.5] },
      }],
    });
    if (changedSecond.usedTemporalHistory || changedSecond.directLights.length !== 2 ||
        changedSecond.sourcePatchRadiance.every((value, index) => value === first.sourcePatchRadiance[index])) {
      throw new Error('changing only the second direct source must change outgoing radiance and reject old history');
    }
    const changedGpu = await runGpuFrame(changedSecond, changedSecond.usedTemporalHistory, 'changed second direct source');
    for (let sample = 0; sample < samples.length; sample += 1) {
      for (let channel = 0; channel < 3; channel += 1) {
        const actual = changedGpu[sample * 4 + channel]!;
        const expected = changedSecond.surfaceIndirectRadiance[sample * 3 + channel]!;
        const error = Math.abs(actual - expected);
        maxError = Math.max(maxError, error);
        if (!Number.isFinite(actual) || error > Math.max(2e-4, Math.abs(expected) * 8e-4)) {
          throw new Error('changed second source CPU/GPU mismatch at ' + sample + '/' + channel +
            ': GPU=' + actual + ', CPU=' + expected + ', error=' + error);
        }
      }
    }

    const noEmission: StaticSceneGLB = {
      ...parsed,
      materials: parsed.materials.map(material => ({
        ...material,
        emissiveFactor: new Float32Array([0, 0, 0]),
        emissiveStrength: 1,
      })),
    };
    const darkFrame = controller.evaluate(noEmission, samples);
    if (darkFrame.usedTemporalHistory || darkFrame.hasOutgoingSource ||
        darkFrame.surfaceIndirectRadiance.some(value => value !== 0)) {
      throw new Error('source change must reset history and preserve exact no-source black');
    }
    const darkGpu = await runGpuFrame(darkFrame, darkFrame.usedTemporalHistory, 'no outgoing source');
    if (!darkGpu.every((value, index) => index % 4 === 3 ? value === 1 : value === 0)) {
      throw new Error('no-source GPU pipeline must output exact black, without ambient fallback');
    }
    if (uncaptured.length) throw new Error('uncaptured WebGPU errors: ' + uncaptured.join('; '));
    return [
      'PASS: selected GLB snapshot → GPU one-bounce solve → temporal → blocker-aware spatial filter → surface interpolation.',
      'Frames: mixed point+directional direct/emissive sources, change to the second source, then source removal; changed source controls reject temporal history.',
      'CPU/GPU first-frame max surface error=' + maxError.toExponential(3) + '; no-source GPU output is exact black.',
      'Caps: 128 patches, 256 blockers, 128 query samples; device and buffer binding limits are enforced by each pass.',
      'This fixture proves data-path parity only. It does not prove image-space material reconstruction, denoising quality, speed, or full GI.',
    ].join('\n');
  } finally {
    controller.dispose();
    device.removeEventListener('uncapturederror', onError);
    interpolationPass?.dispose();
    spatialPass?.dispose();
    temporalPass?.dispose();
    solvePass?.dispose();
    for (const buffer of owned) { try { buffer.destroy(); } catch { /* device-loss cleanup */ } }
    try { device.destroy(); } catch { /* cleanup */ }
  }
}

const status = document.querySelector<HTMLElement>('#status');
if (!status) throw new Error('Missing #status');
void runTerraPatchGiGlbControllerGpuFixture().then(message => {
  status.textContent = message;
  status.dataset.state = 'pass';
}).catch((error: unknown) => {
  status.textContent = 'FAIL · ' + (error instanceof Error ? error.message : String(error));
  status.dataset.state = 'fail';
});
