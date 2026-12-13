import { createViewerHiZLodSceneOwner, type ViewerHiZLodSceneBuildInput } from '../src/terra/viewer/geometry/viewer-hiz-lod-scene-owner.ts';
import { createSelectedDepthColorProbe } from './terra-viewer-hiz-selected-depth-color-probe.ts';

const output = document.querySelector<HTMLPreElement>('#result')!;
let cleanupDiagnostic = '';
const gpuDiagnostics: string[] = [];
let deviceLoss: Promise<void> | undefined;
function timeout<T>(start: () => Promise<T>, milliseconds: number, label: string): Promise<T> {
  if (milliseconds <= 0) return Promise.reject(new Error(label + ' deadline expired'));
  let timer = 0;
  return Promise.race([start(), new Promise<never>((_, reject) => {
    timer = window.setTimeout(() => reject(new Error(label + ' timed out')), milliseconds);
  })]).finally(() => clearTimeout(timer));
}
function check(value: unknown, message: string): asserts value { if (!value) throw new Error(message); }
function matrix(): Float32Array { return new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]); }
function projection(): Float32Array {
  const f = 1 / Math.tan(Math.PI / 6), near = 0.1, far = 50;
  return new Float32Array([f, 0, 0, 0, 0, f, 0, 0, 0, 0, far / (near - far), -1, 0, 0, near * far / (near - far), 0]);
}
type Rect = readonly [number, number, number, number, number];
function geometry(rectangles: readonly Rect[]) {
  const positions: number[] = [], indices: number[] = [];
  for (const [x0, y0, x1, y1, z] of rectangles) {
    const start = positions.length / 3;
    positions.push(x0, y0, z, x1, y0, z, x1, y1, z, x0, y1, z);
    indices.push(start, start + 1, start + 2, start, start + 2, start + 3);
  }
  return { vertices: new Float32Array(positions), indices: new Uint32Array(indices) };
}
function upload(device: GPUDevice, data: Float32Array | Uint32Array, usage: GPUBufferUsageFlags): GPUBuffer {
  const buffer = device.createBuffer({ size: data.byteLength, usage: usage | GPUBufferUsage.COPY_DST });
  device.queue.writeBuffer(buffer, 0, data.buffer as ArrayBuffer, data.byteOffset, data.byteLength);
  return buffer;
}
async function run() {
  const deadline = performance.now() + 45_000;
  const bounded = <T>(start: () => Promise<T>, label: string) => timeout(start, deadline - performance.now(), label);
  check(navigator.gpu, 'WebGPU is unavailable');
  const adapter = await bounded(() => navigator.gpu.requestAdapter(), 'adapter request');
  check(adapter, 'No WebGPU adapter is available');
  if (performance.now() >= deadline) throw new Error('device request deadline expired');
  const pendingDevice = adapter.requestDevice();
  let device: GPUDevice;
  try { device = await bounded(() => pendingDevice, 'device request'); }
  catch (error) { void pendingDevice.then(late => late.destroy()).catch(() => undefined); throw error; }
  device.addEventListener('uncapturederror', event => gpuDiagnostics.push('uncaptured GPU error: ' + event.error.message));
  deviceLoss = device.lost.then(info => { gpuDiagnostics.push('device lost: ' + info.reason + ' ' + info.message); });
  const pendingOwners: Promise<Awaited<ReturnType<typeof createViewerHiZLodSceneOwner>>>[] = [];
  const buffers: GPUBuffer[] = [];
  let owner: Awaited<ReturnType<typeof createViewerHiZLodSceneOwner>> | undefined;
  let colorProbe: ReturnType<typeof createSelectedDepthColorProbe> | undefined;
  try {
    const ring: Rect[] = [
      [-1.5, -1.5, -0.3, 1.5, -3], [0.3, -1.5, 1.5, 1.5, -3],
      [-0.3, -1.5, 0.3, -0.3, -3], [-0.3, 0.3, 0.3, 1.5, -3],
    ];
    const center: Rect = [-0.1, -0.1, 0.1, 0.1, -5];
    const side: Rect = [0.9, -0.1, 1.1, 0.1, -5];
    const coplanar: Rect = [-1.1, -0.1, -0.9, 0.1, -3.000001];
    const geometries = [
      [geometry([...ring, [-0.3, -0.3, 0.3, 0.3, -3]]), geometry(ring)],
      [geometry([center, center]), geometry([center])],
      [geometry([side, side]), geometry([side])],
      [geometry([coplanar, coplanar]), geometry([coplanar])],
    ];
    const levels = geometries.map(group => group.map((geo, index) => {
      const vertexBuffer = upload(device, geo.vertices, GPUBufferUsage.VERTEX);
      const indexBuffer = upload(device, geo.indices, GPUBufferUsage.INDEX);
      buffers.push(vertexBuffer, indexBuffer);
      return { geometryIdentity: {}, vertexBuffer, indexBuffer, indexFormat: 'uint32' as const,
        indexCount: geo.indices.length, triangleCount: geo.indices.length / 3, objectSpaceErrorBound: 0, sourceLevelIndex: index };
    }));
    const world = matrix(), clip = projection(), scene = {};
    const centers = [[0, 0, -3], [0, 0, -5], [1, 0, -5], [-1, 0, -3.000001]];
    const radii = [2.2, 0.15, 0.15, 0.15];
    const mirrored = matrix(); mirrored[0] = -1;
    const worlds = [world, mirrored, world, world];
    const bounds = [
      { min: [-1.5, -1.5, -3], max: [1.5, 1.5, -3] },
      { min: [-0.1, -0.1, -5], max: [0.1, 0.1, -5] },
      { min: [0.9, -0.1, -5], max: [1.1, 0.1, -5] },
      { min: [-1.1, -0.1, -3.0000012], max: [-0.9, 0.1, -3] },
    ];
    const groups = levels.map((level, clusterIndex) => ({
      primitiveIdentity: {}, materialBindingIdentity: {}, alphaMode: 'OPAQUE' as const, levels: level,
      instances: [{ identity: {}, worldMatrix: worlds[clusterIndex]!, localSphere: { center: centers[clusterIndex]!, radius: radii[clusterIndex]! }, clusterIndex }],
    }));
    const depthDraws = levels.map((group, index) => ({
      visible: true, alphaMode: 'OPAQUE' as const, doubleSided: false, vertexBuffer: group[0]!.vertexBuffer,
      indexBuffer: group[0]!.indexBuffer, indexFormat: 'uint32' as const, indexCount: group[0]!.indexCount, modelMatrix: worlds[index]!,
    }));
    const input: ViewerHiZLodSceneBuildInput = {
      sceneIdentity: scene, sceneGeneration: 1, width: 64, height: 64, initialClipFromWorld: clip,
      clusters: bounds.map((bound, index) => ({ bounds: bound,
        draw: { indexCount: levels[index]![0]!.indexCount, firstIndex: 0, baseVertex: 0 } })),
      depthDraws, groups, chainOptions: { vertexStrideBytes: 12, maxDrawCount: 4 },
    };
    colorProbe = createSelectedDepthColorProbe(device, clip, worlds);
    if (performance.now() >= deadline) throw new Error('owner setup deadline expired');
    const firstOwner = createViewerHiZLodSceneOwner(device, input);
    pendingOwners.push(firstOwner);
    owner = await bounded(() => firstOwner, 'owner setup');
    const readbacks: GPUBuffer[] = [];
    const frame = await bounded(() => owner!.renderFrame({
      frameId: 1, sceneGeneration: 1, sceneIdentity: scene, viewportWidthPixels: 64, viewportHeightPixels: 64,
      gate: { enabled: true, directPath: true, staticScene: true, opaqueMaterials: true,
        animationActive: false, skinActive: false, morphActive: false, ssaoActive: false, shadowsActive: false,
        punctualLightsActive: false, clusterActive: false, compactActive: false, sourceBuffersStable: true },
      snapshot: { timestampSeconds: 0, projectionFromView: clip, viewFromWorld: world,
        verticalFovRadians: Math.PI / 3, viewportHeightPixels: 64, nearPlane: 0.1, pixelTolerance: 2 },
      depthDraws, selectedLodDepthClipFromWorld: clip,
      recordIndirect(encoder, drawGroups) {
        colorProbe!.record(encoder, drawGroups);
        for (const group of drawGroups) {
          const size = group.instances.length * group.levels.length * 20;
          const readback = device.createBuffer({ size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
          readbacks.push(readback); buffers.push(readback);
          encoder.copyBufferToBuffer(group.commandsBuffer, group.commandByteOffset, readback, 0, size);
        }
      },
      recordDirect() { throw new Error('Unexpected direct fallback'); },
    }), 'selected-depth frame');
    check(frame.mode === 'gpu-indirect' && frame.occluderDepthMode === 'selected-lod', 'selected-depth frame was not encoded');
    await bounded(() => frame.completion, 'selected-depth completion');
    const snapshots = await bounded(() => Promise.all(readbacks.map(async buffer => {
      await buffer.mapAsync(GPUMapMode.READ);
      const result = buffer.getMappedRange().slice(0);
      buffer.unmap();
      return result;
    })), 'selected-depth readback');
    for (const buffer of readbacks) buffer.destroy();
    const flags = snapshots.map(bytes => {
      const view = new DataView(bytes);
      return [view.getUint32(4, true), view.getUint32(24, true)];
    });
    check(JSON.stringify(flags) === JSON.stringify([[0, 1], [0, 1], [0, 0], [0, 1]]),
      'Expected ring, mirrored rear through hole and near-coplanar object visible; other rear object occluded: ' + JSON.stringify(flags));
    const baselinePixels = await bounded(() => colorProbe!.read(), 'baseline pixels');
    const sample = owner.publishReadback(1, 1, snapshots);
    check(sample.state === 'available' && sample.submittedTriangleInstances === 12,
      'Actual selected triangle count must be 8 ring + 2 visible rear + 2 coplanar');
    await bounded(() => owner!.dispose(), 'first owner cleanup');
    if (performance.now() >= deadline) throw new Error('compact owner setup deadline expired');
    const nextOwner = createViewerHiZLodSceneOwner(device, { ...input, compaction: true, compactionSelectedDepth: true });
    pendingOwners.push(nextOwner);
    owner = await bounded(() => nextOwner, 'compact owner setup');
    const compactReadbacks: GPUBuffer[] = [];
    const compact = await bounded(() => owner!.renderFrame({
      frameId: 1, sceneGeneration: 1, sceneIdentity: scene, viewportWidthPixels: 64, viewportHeightPixels: 64,
      gate: { enabled: true, directPath: true, staticScene: true, opaqueMaterials: true,
        animationActive: false, skinActive: false, morphActive: false, ssaoActive: false, shadowsActive: false,
        punctualLightsActive: false, clusterActive: false, compactActive: false, sourceBuffersStable: true },
      snapshot: { timestampSeconds: 0, projectionFromView: clip, viewFromWorld: world,
        verticalFovRadians: Math.PI / 3, viewportHeightPixels: 64, nearPlane: 0.1, pixelTolerance: 2 },
      depthDraws, selectedLodDepthClipFromWorld: clip, selectedLodDepthColorMatrices: worlds,
      recordIndirect() { throw new Error('Unexpected noncompact path'); },
      recordCompacted(encoder, rawGroups, buckets) {
        colorProbe!.record(encoder, rawGroups, buckets);
        for (let groupIndex = 0; groupIndex < rawGroups.length; groupIndex++) {
          const groupBuckets = buckets.filter(bucket => bucket.groupIndex === groupIndex);
          const first = groupBuckets[0]!;
          check(groupBuckets.length === 2 * rawGroups[groupIndex]!.levels.length && first.commandByteOffset === 0,
            'Compact bucket layout changed');
          const readback = device.createBuffer({ size: groupBuckets.length * 20,
            usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
          compactReadbacks.push(readback); buffers.push(readback);
          encoder.copyBufferToBuffer(first.commandsBuffer, 0, readback, 0, readback.size);
        }
      },
      recordDirect() { throw new Error('Unexpected compact direct fallback'); },
    }), 'compact selected-depth frame');
    check(compact.mode === 'gpu-indirect' && compact.occluderDepthMode === 'selected-lod',
      'compact selected-depth frame was not encoded');
    await bounded(() => compact.completion, 'compact completion');
    const compactBytes = await bounded(() => Promise.all(compactReadbacks.map(async buffer => {
      await buffer.mapAsync(GPUMapMode.READ); const bytes = buffer.getMappedRange().slice(0);
      buffer.unmap(); return bytes;
    })), 'compact readback');
    for (const buffer of compactReadbacks) buffer.destroy();
    const compactFlags = compactBytes.map(bytes => {
      const data = new DataView(bytes);
      return [0, 1, 2, 3].map(bucket => data.getUint32(bucket * 20 + 4, true));
    });
    check(JSON.stringify(compactFlags) === JSON.stringify([[0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 0, 0], [0, 1, 0, 0]]),
      'Compact selected-depth actual winding/level readback mismatch: ' + JSON.stringify(compactFlags));
    const compactPixels = await bounded(() => colorProbe!.read(), 'compact pixels');
    check(compactPixels.length === baselinePixels.length && compactPixels.every((value, index) => value === baselinePixels[index]),
      'compact selected-depth color pixels differ from ordinary selected-depth');
    const pixel = (x: number, y: number) => baselinePixels.subarray((y * 64 + x) * 4, (y * 64 + x) * 4 + 4);
    check(pixel(32, 32)[1] === 255 && pixel(16, 32)[0] === 255 && pixel(43, 32)[0] === 255,
      'expected visible mirrored center through hole and red occluder around it');
    const compactSample = owner.publishReadback(1, 1, compactBytes);
    check(compactSample.state === 'available' && compactSample.submittedTriangleInstances === 12 &&
      compactSample.visibleInstanceCount === 3, 'Compact indirect totals differ: ' + JSON.stringify(compactSample));
    check(gpuDiagnostics.length === 0, 'GPU diagnostic: ' + gpuDiagnostics.join(' | '));
    output.dataset.state = 'pass';
    output.textContent = 'PASS: owner selected-depth and compact readback + test-shader color parity: mirrored hole, hidden rear, near-coplanar visibility, 12 triangles. This does not check public PBR pixel parity or performance.';
  } finally {
    // Await every candidate, including late setup, before releasing borrowed buffers.
    // A timeout reports pending cleanup; the continuation retains all resources.
    const cleanupTask = (async () => {
      const settled = await Promise.allSettled(pendingOwners.map(async candidate => (await candidate).dispose()));
      const failure = settled.find(result => result.status === 'rejected');
      if (failure?.status === 'rejected') throw failure.reason;
      colorProbe?.dispose();
      for (const buffer of buffers) buffer.destroy();
      device.destroy();
    })();
    try { await timeout(() => cleanupTask, 5000, 'owner cleanup'); }
    catch (error) {
      cleanupDiagnostic = '\nCleanup pending or failed; borrowed resources retained: ' + String(error);
      output.dataset.state = 'fail'; output.textContent += cleanupDiagnostic;
    }
  }
}
// Selected-depth occlusion is disabled until conservative bounds and raster depth are proven.
// Keep the fixture available for future re-enablement without claiming a GPU pass.
void run;
output.dataset.state = 'skip';
output.textContent = 'SKIP: selected-depth occlusion is unsupported pending conservative bounds and depth proof.';
