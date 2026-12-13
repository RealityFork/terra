import { solveTerraDiffusePatchGiCpu, type TerraGiTriangle } from '../src/terra/gi/patch/patch-diffuse-gi.ts';
import { createTerraPatchDiffuseGiGpuPass } from '../src/terra/gi/patch/patch-diffuse-gi-gpu.ts';
import {
  createTerraTemporalGpuPass,
  type TerraTemporalGpuPass,
} from '../src/terra/gi/temporal/gi-temporal-accumulation-gpu.ts';
import {
  areTerraPatchGiTemporalSignaturesEqual,
  createTerraPatchGiCpuTemporalAccumulator,
  createTerraPatchGiTemporalSignature,
} from '../src/terra/gi/patch/patch-gi-temporal.ts';
import { prepareTerraPatchGiGlbFrameSnapshot } from '../src/terra/gi/patch/patch-gi-glb-render.ts';
import { parseStaticSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';
import { createViewerPatchGiEmissiveSampleGlb } from './support/terra/viewer/viewer-patch-gi-emissive-sample.ts';

function wallAtX(x: number): TerraGiTriangle[] {
  return [
    { a: [x, 3, -3], b: [x, 7, -3], c: [x, 7, 1] },
    { a: [x, 3, -3], b: [x, 7, 1], c: [x, 3, 1] },
  ];
}

function gpuBytes(values: Float32Array): Uint8Array<ArrayBuffer> {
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

export async function runViewerPatchGiTemporalGpuFixture(): Promise<string> {
  if (!navigator.gpu) throw new Error('WebGPU is unavailable');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('No WebGPU adapter is available');
  const device = await adapter.requestDevice();
  const errors: string[] = [];
  const onError = (event: Event) => errors.push((event as GPUUncapturedErrorEvent).error.message);
  device.addEventListener('uncapturederror', onError);

  const buffers: GPUBuffer[] = [];
  let gi: Awaited<ReturnType<typeof createTerraPatchDiffuseGiGpuPass>> | undefined;
  let temporal: TerraTemporalGpuPass | undefined;
  try {
    const parsed = parseStaticSceneGLB(
      createViewerPatchGiEmissiveSampleGlb(),
      undefined,
      { emissiveStrengthHandling: 'external' },
    );
    const initial = prepareTerraPatchGiGlbFrameSnapshot(parsed, {
      kind: 'point', light: { position: [0, 0, 0], intensity: [0, 0, 0] },
    });
    const patchCount = initial.patches.length;
    const maxBlockers = initial.blockerTriangles.length + 2;
    gi = await createTerraPatchDiffuseGiGpuPass(device, patchCount, maxBlockers);
    const byteCount = patchCount * 16;
    const makeBuffer = (label: string, size: number, usage: GPUBufferUsageFlags): GPUBuffer => {
      const buffer = device.createBuffer({ label, size, usage });
      buffers.push(buffer);
      return buffer;
    };
    const depth = makeBuffer('temporal fixture current depth', patchCount * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
    const normals = makeBuffer('temporal fixture current normals', byteCount, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
    const history = makeBuffer('temporal fixture history radiance', byteCount, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
    const uv = makeBuffer('temporal fixture identity UV', patchCount * 8, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
    const readback = makeBuffer('temporal fixture readback', byteCount, GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ);
    device.queue.writeBuffer(depth, 0, gpuBytes(new Float32Array(patchCount)));
    const identityUv = new Float32Array(patchCount * 2);
    const normalData = new Float32Array(byteCount / 4);
    for (let index = 0; index < patchCount; index += 1) {
      identityUv[index * 2] = (index + 0.5) / patchCount;
      identityUv[index * 2 + 1] = 0.5;
    }
    temporal = await createTerraTemporalGpuPass(device, {
      width: patchCount,
      height: 1,
      historyWidth: patchCount,
      historyHeight: 1,
      buffers: {
        currentRadiance: gi.outputBuffer,
        currentDepth: depth,
        currentNormals: normals,
        historyRadiance: history,
        historyDepth: depth,
        historyNormals: normals,
        historyUv: uv,
      },
      options: {
        historyWeight: 0.6,
        depthThreshold: 0,
        normalDotThreshold: 0.999,
        neighborhoodClampExpansion: 1e4,
      },
      historyValid: false,
    });
    device.queue.writeBuffer(uv, 0, gpuBytes(identityUv));

    const cpuTemporal = createTerraPatchGiCpuTemporalAccumulator({ historyWeight: 0.6, maxPatches: patchCount });
    let previousSignature: Float32Array | undefined;
    const results: Array<{ label: string; rgb: Float32Array; energy: number; usedHistory: boolean; maxError: number }> = [];

    const run = async (label: string, wallX: number): Promise<void> => {
      const snapshot = prepareTerraPatchGiGlbFrameSnapshot(parsed, {
        kind: 'point',
        light: { position: [0, 0, 0], intensity: [0, 0, 0] },
      });
      if (snapshot.kind !== 'gi' || snapshot.patches.length !== patchCount) {
        throw new Error('fixture expected the original bounded emissive GLB topology');
      }
      const blockers = [...snapshot.blockerTriangles, ...wallAtX(wallX)];
      const signature = createTerraPatchGiTemporalSignature({
        patches: snapshot.patches,
        blockers,
        sourceValues: [wallX, 0, 0, 0],
      });
      for (let index = 0; index < patchCount; index += 1) {
        const n = snapshot.patches[index]!.normal;
        normalData.set([n[0], n[1], n[2], 0], index * 4);
      }
      device.queue.writeBuffer(normals, 0, gpuBytes(normalData));
      const currentCpu = solveTerraDiffusePatchGiCpu(snapshot.patches, blockers);
      const currentGpu = gi!.encode(snapshot.patches, blockers);
      const cpuRgba = new Float32Array(patchCount * 4);
      for (let index = 0; index < patchCount; index += 1) {
        cpuRgba.set([
          currentCpu[index * 3]!, currentCpu[index * 3 + 1]!, currentCpu[index * 3 + 2]!, 1,
        ], index * 4);
      }
      const cpuResult = cpuTemporal.accumulate(
        new Float32Array(Array.from({ length: patchCount * 3 }, (_, item) => cpuRgba[Math.floor(item / 3) * 4 + item % 3]!)),
        signature,
      );
      const historyValid = areTerraPatchGiTemporalSignaturesEqual(previousSignature, signature);
      if (historyValid !== cpuResult.usedHistory) throw new Error(label + ': CPU/GPU history validity diverged');
      temporal!.update({
        historyWeight: 0.6,
        depthThreshold: 0,
        normalDotThreshold: 0.999,
        neighborhoodClampExpansion: 1e4,
      }, historyValid);
      const encoder = device.createCommandEncoder({ label: 'GI compute, temporal accumulation and readback' });
      temporal!.encode(encoder);
      encoder.copyBufferToBuffer(temporal!.outputBuffer, 0, history, 0, byteCount);
      encoder.copyBufferToBuffer(temporal!.outputBuffer, 0, readback, 0, byteCount);
      device.queue.submit([encoder.finish()]);
      const packed = await readMapped(readback);
      const rgb = new Float32Array(patchCount * 3);
      let energy = 0;
      let maxError = 0;
      for (let index = 0; index < patchCount; index += 1) {
        for (let channel = 0; channel < 3; channel += 1) {
          const actual = packed[index * 4 + channel]!;
          const expected = cpuResult.radiance[index * 3 + channel]!;
          const error = Math.abs(actual - expected);
          maxError = Math.max(maxError, error);
          const tolerance = Math.max(2e-5, Math.abs(expected) * 4e-4);
          if (!Number.isFinite(actual) || error > tolerance) {
            throw new Error(label + ' temporal CPU/GPU mismatch at patch ' + index + ', channel ' + channel +
              ': GPU=' + actual + ', CPU=' + expected + ', tolerance=' + tolerance);
          }
          rgb[index * 3 + channel] = actual;
          energy += actual;
        }
      }
      results.push({ label, rgb, energy, usedHistory: cpuResult.usedHistory, maxError });
      previousSignature = signature;
    };

    await run('emitter and wall fixed: first frame', 7);
    await run('emitter and wall unchanged: history accepted', 7);
    await run('wall moved out of source path: history rejected', 24);
    const [first, stable, moved] = results;
    if (first!.usedHistory || !stable!.usedHistory || moved!.usedHistory) {
      throw new Error('expected history acceptance only while source and scene snapshot remain unchanged');
    }
    if (!(first!.energy > 0 && moved!.energy > 0) || Math.abs(first!.energy - moved!.energy) < 1e-6) {
      throw new Error('moving the opaque wall did not change the indirect source response');
    }
    if (moved!.rgb.some((value, index) => Math.abs(value - solveTerraDiffusePatchGiCpu(
      [...initial.patches],
      [...initial.blockerTriangles, ...wallAtX(24)],
    )[index]!) > Math.max(2e-5, Math.abs(value) * 4e-4))) {
      throw new Error('moved-wall output retained stale history (ghosting)');
    }
    if (errors.length) throw new Error('uncaptured WebGPU errors: ' + errors.join('; '));
    return [
      'PASS: parsed emissive GLB → production one-bounce solver → production temporal GPU pass.',
      ...results.map(item => item.label + ': energy=' + item.energy.toExponential(6) +
        ', history=' + (item.usedHistory ? 'accepted' : 'rejected') + ', max CPU/GPU error=' + item.maxError.toExponential(3)),
      'Fixture checks identity patch reprojection and exact scene/source signature invalidation. GPU was not run by the author.',
      'This is bounded one-bounce diffuse patch transport with temporal filtering; it is not full GI and adds no ambient/IBL term.',
    ].join('\n');
  } finally {
    device.removeEventListener('uncapturederror', onError);
    temporal?.dispose();
    gi?.dispose();
    for (const buffer of buffers) { try { buffer.destroy(); } catch { /* device loss cleanup */ } }
    try { device.destroy(); } catch { /* cleanup */ }
  }
}

const status = document.querySelector<HTMLElement>('#status');
if (!status) throw new Error('Missing #status');
void runViewerPatchGiTemporalGpuFixture().then((message) => {
  status.textContent = message;
  status.dataset.state = 'pass';
}).catch((error: unknown) => {
  status.textContent = 'FAIL · ' + (error instanceof Error ? error.message : String(error));
  status.dataset.state = 'fail';
});
