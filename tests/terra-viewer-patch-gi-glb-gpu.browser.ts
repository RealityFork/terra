import {
  packTerraPatchGiPatches,
  solveTerraDiffusePatchGiCpu,
  type TerraDiffusePatch,
  type TerraGiTriangle,
} from '../src/terra/gi/patch/patch-diffuse-gi.ts';
import { createTerraPatchDiffuseGiGpuPass } from '../src/terra/gi/patch/patch-diffuse-gi-gpu.ts';
import { parseStaticSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';
import { createViewerCsmOffCameraCasterSampleGlb } from './support/terra/viewer/viewer-csm-off-camera-sample.ts';
import { createViewerPatchGiEmissiveSampleGlb } from './support/terra/viewer/viewer-patch-gi-emissive-sample.ts';
import {
  prepareTerraPatchGiGlbFrameSnapshot,
} from '../src/terra/gi/patch/patch-gi-glb-render.ts';
import { prepareViewerPatchGiScene } from '../src/terra/viewer/viewer-patch-gi-scene-adapter.ts';

interface CaseResult {
  readonly label: string;
  readonly cpu: Float32Array;
  readonly gpu: Float32Array;
  readonly geometry: Float32Array;
  readonly energy: number;
  readonly maxAbsError: number;
  readonly patches: readonly TerraDiffusePatch[];
}

function sum(values: Float32Array): number {
  let total = 0;
  for (const value of values) total += value;
  return total;
}

const addedWall: readonly TerraGiTriangle[] = [
  { a: [5, 5, 1], b: [5, 11, 1], c: [5, 11, 7] },
  { a: [5, 5, 1], b: [5, 11, 7], c: [5, 5, 7] },
];

function wallAtX(x: number): readonly TerraGiTriangle[] {
  return [
    { a: [x, 3, -3], b: [x, 7, -3], c: [x, 7, 1] },
    { a: [x, 3, -3], b: [x, 7, 1], c: [x, 3, 1] },
  ];
}

async function readGpuOutput(
  device: GPUDevice,
  output: GPUBuffer,
  byteLength: number,
  readback: GPUBuffer,
): Promise<Float32Array> {
  const encoder = device.createCommandEncoder({ label: 'GLB patch GI readback' });
  encoder.copyBufferToBuffer(output, 0, readback, 0, byteLength);
  device.queue.submit([encoder.finish()]);
  await readback.mapAsync(GPUMapMode.READ);
  const result = new Float32Array(readback.getMappedRange().slice(0));
  readback.unmap();
  return result;
}

async function runCase(
  device: GPUDevice,
  pass: Awaited<ReturnType<typeof createTerraPatchDiffuseGiGpuPass>>,
  readback: GPUBuffer,
  label: string,
  lightPosition: readonly [number, number, number] | null,
  useAddedWall: boolean,
  instanceOffset: readonly [number, number] = [0, 0],
  emissiveScene = false,
  movedWallX?: number,
): Promise<CaseResult> {
  const parsed = emissiveScene
    ? parseStaticSceneGLB(createViewerPatchGiEmissiveSampleGlb(), undefined, { emissiveStrengthHandling: 'external' })
    : parseStaticSceneGLB(createViewerCsmOffCameraCasterSampleGlb());
  const movedInstance = parsed.scene.meshInstances.find(instance => instance.meshIndex === 1);
  if (!movedInstance) throw new Error('sample GLB is missing its second instance');
  if (instanceOffset[0] !== 0 || instanceOffset[1] !== 0) {
    const matrix = new Float32Array(movedInstance.node.localMatrix);
    matrix[12] = matrix[12]! + instanceOffset[0];
    matrix[14] = matrix[14]! + instanceOffset[1];
    movedInstance.node.setLocalMatrix(matrix);
  }

  const snapshot = prepareTerraPatchGiGlbFrameSnapshot(parsed, {
    kind: 'point',
    light: {
      position: lightPosition ?? [4, 12, 4],
      intensity: lightPosition === null ? [0, 0, 0] : [1000, 1000, 1000],
    },
  });
  if (snapshot.kind !== 'gi') throw new Error('unexpected GI budget fallback in fixture');
  const patches = snapshot.patches;
  const blockerTriangles = snapshot.blockerTriangles;
  const renderGeometry = snapshot.packedWorldVertices;
  const packedAgain = packTerraPatchGiPatches(snapshot.patches);
  if (packedAgain.length !== snapshot.packedPatches.length ||
      packedAgain.some((value, index) => value !== snapshot.packedPatches[index])) {
    throw new Error(label + ' CPU patch data diverged from its same-frame packed GPU snapshot');
  }
  const extraWall = movedWallX === undefined ? (useAddedWall ? addedWall : []) : wallAtX(movedWallX);
  const blockers = [...blockerTriangles, ...extraWall];
  const cpu = solveTerraDiffusePatchGiCpu(patches, blockers);
  const output = pass.encode(patches, blockers);
  const gpuPacked = await readGpuOutput(device, output, patches.length * 16, readback);
  const gpu = new Float32Array(patches.length * 3);
  let maxAbsError = 0;
  for (let patch = 0; patch < patches.length; patch += 1) {
    for (let channel = 0; channel < 3; channel += 1) {
      const expected = cpu[patch * 3 + channel]!;
      const actual = gpuPacked[patch * 4 + channel]!;
      const error = Math.abs(actual - expected);
      maxAbsError = Math.max(maxAbsError, error);
      const tolerance = Math.max(2e-5, Math.abs(expected) * 3e-4);
      if (!Number.isFinite(actual) || error > tolerance) {
        throw new Error(label + ' CPU/GPU mismatch patch ' + patch + ', channel ' + channel +
          ': GPU=' + actual + ', CPU=' + expected + ', tolerance=' + tolerance);
      }
      gpu[patch * 3 + channel] = actual;
    }
  }
  return { label, cpu, gpu, geometry: renderGeometry, energy: sum(gpu), maxAbsError, patches };
}

export async function runViewerPatchGiGlbGpuFixture(): Promise<string> {
  if (!navigator.gpu) throw new Error('WebGPU is unavailable');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('No WebGPU adapter is available');
  const device = await adapter.requestDevice();
  const diagnostics: string[] = [];
  const onError = (event: Event) => diagnostics.push((event as GPUUncapturedErrorEvent).error.message);
  device.addEventListener('uncapturederror', onError);
  let pass: Awaited<ReturnType<typeof createTerraPatchDiffuseGiGpuPass>> | undefined;
  let readback: GPUBuffer | undefined;
  try {
    const parsed = parseStaticSceneGLB(createViewerCsmOffCameraCasterSampleGlb());
    const base = prepareViewerPatchGiScene(parsed);
    const patchCapacity = base.patches.length;
    const triangleCapacity = base.blockerTriangles.length + addedWall.length;
    pass = await createTerraPatchDiffuseGiGpuPass(device, patchCapacity, triangleCapacity);
    readback = device.createBuffer({
      label: 'GLB patch GI fixture readback',
      size: pass.capacity.outputBufferBytes,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });

    const cases: CaseResult[] = [];
    cases.push(await runCase(device, pass, readback, 'point light position A', [30, -5, 0], false));
    cases.push(await runCase(device, pass, readback, 'point light moved', [0, 20, 0], false));
    cases.push(await runCase(device, pass, readback, 'no direct source', null, false));
    cases.push(await runCase(device, pass, readback, 'explicit opaque blocker', [30, -5, 0], true));
    cases.push(await runCase(device, pass, readback, 'translated second GLB instance, same-frame CPU/GPU', [30, -5, 0], false, [2, -1.5]));
    cases.push(await runCase(device, pass, readback, 'emissive GLB with zero direct intensity', null, false, [0, 0], true));
    cases.push(await runCase(device, pass, readback, 'emissive bounce with blocker in path', null, false, [0, 0], true, 7));
    cases.push(await runCase(device, pass, readback, 'emissive bounce after blocker moves out of path', null, false, [0, 0], true, 24));

    const [lightA, moved, noSource, blocked, translated, emissiveNoDirect, emissiveBlocked, emissiveClear] = cases as CaseResult[];
    if (!(lightA.energy > 0 && moved.energy > 0 && Math.abs(lightA.energy - moved.energy) > 1e-5)) {
      throw new Error('moving the source did not produce a measurable nonzero indirect response');
    }
    if (!noSource.cpu.every(value => value === 0) || !noSource.gpu.every(value => value === 0)) {
      throw new Error('no-source case should produce exact zero one-bounce output');
    }
    if (!(blocked.energy > 0 && blocked.energy < lightA.energy)) {
      throw new Error('explicit blocker should attenuate, but not erase, this scene response');
    }
    if (translated.geometry.every((value, index) => value === lightA.geometry[index])) {
      throw new Error('translated GLB instance did not update the same-frame world-space geometry snapshot');
    }
    if (!(translated.energy > 0)) throw new Error('translated-instance one-bounce response unexpectedly vanished');
    if (!(emissiveNoDirect.energy > 0) ||
        !emissiveNoDirect.patches[0]!.radiance.every((value, channel) =>
          Math.abs(value - [2, 1, Math.fround(0.4)][channel]!) < 1e-6)) {
      throw new Error('emissive zero-direct case must retain the parsed linear factor × strength as outgoing radiance');
    }
    if (!(emissiveBlocked.energy > 0 && emissiveBlocked.energy < emissiveNoDirect.energy)) {
      throw new Error('moving an opaque wall into the emissive path should reduce, not erase, the GPU/CPU bounce');
    }
    if (!(emissiveClear.energy > emissiveBlocked.energy)) {
      throw new Error('moving the blocker out of the emissive path should restore indirect output');
    }
    if (diagnostics.length) throw new Error('uncaptured WebGPU errors: ' + diagnostics.join('; '));

    const details = cases.map(item =>
      item.label + ': RGB-sum=' + item.energy.toExponential(6) +
      ', maxAbs=' + item.maxAbsError.toExponential(3),
    );
    return [
      'PASS: generated static GLB → per-frame scene adapter snapshot → production one-bounce GPU solver.',
      'CPU reference and GPU solver consume the same patch/blocker snapshot; patch packing is checked for all cases.',
      'GPU/CPU tolerance is max(2e-5, 3e-4 relative).',
      ...details,
      'Added emissive cases use a parsed KHR_materials_emissive_strength GLB at zero direct intensity; an opaque wall is moved into and out of its indirect path. The translated-instance case updates its world transform before snapshot creation. This is one bounded diffuse bounce, not full scene GI.',
    ].join('\n');
  } finally {
    device.removeEventListener('uncapturederror', onError);
    try { if (readback?.mapState === 'mapped') readback.unmap(); } catch { /* cleanup after device loss */ }
    try { readback?.destroy(); } catch { /* cleanup after device loss */ }
    try { pass?.dispose(); } finally { try { device.destroy(); } catch { /* cleanup after device loss */ } }
  }
}

const status = document.querySelector<HTMLElement>('#status');
if (!status) throw new Error('Missing #status');
void runViewerPatchGiGlbGpuFixture()
  .then((message) => {
    status.textContent = message;
    status.dataset.state = 'pass';
  })
  .catch((error: unknown) => {
    status.textContent = 'FAIL · ' + (error instanceof Error ? error.message : String(error));
    status.dataset.state = 'fail';
  });
