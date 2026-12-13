import test from 'node:test';
import assert from 'node:assert/strict';
import { createViewerHiZLodController } from '../src/terra/viewer/geometry/viewer-hiz-lod-controller.ts';
import { multiplyViewerHiZMatrices, snapshotViewerHiZLodFrame } from '../src/terra/viewer/geometry/viewer-hiz-lod-indirect-compose.ts';
import { mat4 } from '../src/math.ts';

test('controller builds once, submits one direct fallback, validates snapshots and awaits retirement', async () => {
  const matrix = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
  const source = { triangleCount: 1, objectSpaceErrorBound: 0 };
  const gpuBuffer = {};
  const item = {
    primitive: {}, geometry: { vertexBuffer: gpuBuffer, indexBuffer: gpuBuffer, indexCount: 3 },
    material: { alphaMode: 'OPAQUE', doubleSided: false, materialBindGroup: {}, usesPbrUv1: false,
      usesNormalOcclusionUv: false, usesNormalOcclusionUv1: false },
    instance: { visible: true, node: { worldMatrix: matrix }, modelBindGroup: {} },
    attributeAwareLod: { sourceGeometry: { vertexBuffer: gpuBuffer, indexBuffer: gpuBuffer, indexCount: 3 },
      primitiveLod: { prepared: { levels: [source] }, gpuLevels: [], localSphere: { center: [0, 0, 0], radius: 1 } } },
  };
  const gate = { enabled: true, directPath: true, staticScene: true, opaqueMaterials: true,
    animationActive: false, skinActive: false, morphActive: false, ssaoActive: false, shadowsActive: false,
    punctualLightsActive: false, clusterActive: false, compactActive: false, sourceBuffersStable: true };
  const state: any = { device: {}, deviceActive: true, scene: {}, cluster: { prepared: {} }, clusterAdapter: {},
    drawItems: [item], gate, width: 64, height: 64, view: matrix, projection: matrix, viewProjection: matrix,
    radius: 1, postBlocked: false, pixelTolerance: 2, selectedDepthEligible: true };
  let selectedDepthMatrix: Float32Array | undefined;
  let indirectFrame = false;
  let boundsCalls = 0, builds = 0, fallbackFrames = 0, disposed = 0, releaseDispose!: () => void;
  const retirementFence = new Promise<void>(resolve => { releaseDispose = resolve; });
  const statuses: string[] = [];
  const pass: any = { setPipeline() {}, setBindGroup() {}, setIndexBuffer() {}, drawIndexed() {} };
  const owner: any = {
    sceneIdentity: state.scene, sceneGeneration: 1,
    async renderFrame(input: any) {
      selectedDepthMatrix = input.selectedLodDepthClipFromWorld;
      if (indirectFrame) return { mode: 'gpu-indirect', occluderDepthMode: 'disabled', completion: Promise.resolve() };
      input.recordDirect({});
      fallbackFrames += 1;
      return { mode: 'direct-fallback', reason: 'gpu-frame-in-flight', completion: Promise.resolve() };
    },
    dispose() { disposed += 1; return retirementFence; },
  };
  const factories: any = {
    buildBounds(input: any) { boundsCalls += 1; return { state: 'ready',
      drawItems: input.drawItems.map(() => ({ worldBounds: { min: [-1, -1, -1], max: [1, 1, 1] } })) }; },
    adapt(input: any) {
      const initial = Array.from(input.drawItems[0].worldMatrix);
      return { state: 'ready', drawItems: input.drawItems, buildInput: { ...input, groups: [{}], depthDraws: [] },
        mapping: [{ drawOrderIndex: 0, drawItemIdentity: item, groupIndex: 0, instanceIndex: 0 }],
        validateCurrent(current: any) { return Array.from(current[0].worldMatrix).some((x, i) => x !== initial[i]) ? 'instance-transform-changed' : undefined; } };
    },
    async createOwner() { builds += 1; return owner; },
  };
  const context: any = { read: () => state, setStatus: (message: string) => statuses.push(message),
    setLodStatus() {}, encodeColorAndPost(_encoder: any, draw: any) { draw(pass); },
    pipelineForDrawItem() { return {}; }, bindGeometry() {} };
  const controller = createViewerHiZLodController(context, factories);
  assert.equal(await controller.render(0), false, 'setup leaves the ordinary frame to viewer');
  await Promise.resolve();
  assert.equal(await controller.render(16), true, 'owner already submitted its direct fallback');
  assert.equal(fallbackFrames, 1);
  assert.equal(builds, 1);
  assert.equal(boundsCalls, 1, 'current-frame validation reuses conservative bounds');
  assert.equal(selectedDepthMatrix, matrix, 'audited PBR passes the actual color matrix for exact comparison');
  indirectFrame = true;
  assert.equal(await controller.render(20), true);
  assert.match(statuses.at(-1)!, /GPU LOD active · occlusion disabled/);
  indirectFrame = false;
  state.selectedDepthEligible = false;
  assert.equal(await controller.render(24), true);
  assert.notDeepEqual([...selectedDepthMatrix!], [...matrix], 'unaudited coverage disables occluders');
  matrix[12] = 3;
  assert.equal(await controller.render(32), false, 'changed transform forces ordinary viewer frame');
  assert.equal(disposed, 1);
  let retired = false;
  void controller.retirement.then(() => { retired = true; });
  await Promise.resolve();
  assert.equal(retired, false, 'borrowed buffers remain live while owner retirement is pending');
  releaseDispose();
  await controller.retirement;
  assert.equal(retired, true);
  assert.ok(statuses.some(value => value.includes('scene or viewport changed')));
});

test('a frame completing after Hi-Z disable cannot publish stale status', async () => {
  const matrix = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
  const source = { triangleCount: 1, objectSpaceErrorBound: 0 };
  const geometry = { vertexBuffer: {}, indexBuffer: {}, indexCount: 3 };
  const item = { primitive: {}, geometry, material: { alphaMode: 'OPAQUE' },
    instance: { visible: true, node: { worldMatrix: matrix } }, attributeAwareLod: { sourceGeometry: geometry,
      primitiveLod: { prepared: { levels: [source] }, gpuLevels: [], localSphere: { center: [0, 0, 0], radius: 1 } } } };
  const state: any = { device: {}, deviceActive: true, scene: {}, cluster: { prepared: {} }, clusterAdapter: {},
    drawItems: [item], gate: { enabled: true, directPath: true, staticScene: true, opaqueMaterials: true,
      skinActive: false, morphActive: false, ssaoActive: false, shadowsActive: false, punctualLightsActive: false,
      sourceBuffersStable: true }, width: 64, height: 64, view: matrix, projection: matrix, viewProjection: matrix,
    radius: 1, postBlocked: false, pixelTolerance: 2 };
  let completeFrame!: (result: any) => void;
  const frame = new Promise<any>(resolve => { completeFrame = resolve; });
  const owner = { sceneIdentity: state.scene, sceneGeneration: 1, renderFrame: () => frame, dispose: async () => {} };
  const factories: any = {
    buildBounds(input: any) { return { state: 'ready', drawItems: input.drawItems.map(() => ({ worldBounds: {} })) }; },
    adapt(input: any) { return { state: 'ready', drawItems: input.drawItems, buildInput: { ...input, groups: [{}], depthDraws: [] },
      mapping: [{ drawOrderIndex: 0, drawItemIdentity: item, groupIndex: 0, instanceIndex: 0 }], validateCurrent() {} }; },
    async createOwner() { return owner; },
  };
  const statuses: string[] = [];
  const controller = createViewerHiZLodController({ read: () => state, setStatus: (s: string) => statuses.push(s), setLodStatus: (s: string) => statuses.push(s) } as any, factories);
  assert.equal(await controller.render(0), false); await Promise.resolve();
  const pending = controller.render(16);
  controller.disable(); state.gate.enabled = false;
  const before = statuses.length;
  completeFrame({ mode: 'direct-fallback', reason: 'old scene', completion: Promise.resolve() });
  assert.equal(await pending, false);
  assert.equal(statuses.length, before);
  await controller.retirement;
});

test('retirement waits for a stale candidate setup before releasing borrowed geometry', async () => {
  const matrix = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
  const source = { triangleCount: 1, objectSpaceErrorBound: 0 };
  const geometry = { vertexBuffer: {}, indexBuffer: {}, indexCount: 3 };
  const item = { primitive: {}, geometry, material: { alphaMode: 'OPAQUE' },
    instance: { visible: true, node: { worldMatrix: matrix } },
    attributeAwareLod: { sourceGeometry: geometry, primitiveLod: {
      prepared: { levels: [source] }, gpuLevels: [], localSphere: { center: [0, 0, 0], radius: 1 },
    } },
  };
  const gate = { enabled: true, directPath: true, staticScene: true, opaqueMaterials: true,
    skinActive: false, morphActive: false, ssaoActive: false, shadowsActive: false,
    punctualLightsActive: false, sourceBuffersStable: true };
  const state: any = { device: {}, deviceActive: true, scene: {}, cluster: { prepared: {} }, clusterAdapter: {},
    drawItems: [item], gate, width: 64, height: 64, view: matrix, projection: matrix, viewProjection: matrix,
    radius: 1, postBlocked: false, pixelTolerance: 2 };
  let completeBuild!: (owner: any) => void;
  let finishDispose!: () => void;
  let disposed = false;
  const building = new Promise<any>(resolve => { completeBuild = resolve; });
  const disposeFence = new Promise<void>(resolve => { finishDispose = resolve; });
  const factories: any = {
    buildBounds(input: any) { return { state: 'ready', drawItems: input.drawItems.map(() => ({
      worldBounds: { min: [-1, -1, -1], max: [1, 1, 1] },
    })) }; },
    adapt(input: any) { return { state: 'ready', buildInput: { ...input, groups: [{}] } }; },
    createOwner() { return building; },
  };
  const controller = createViewerHiZLodController({ read: () => state, setStatus() {}, setLodStatus() {} } as any, factories);
  assert.equal(await controller.render(0), false);
  const retirement = controller.retire();
  let retired = false;
  void retirement.then(() => { retired = true; });
  completeBuild({ dispose() { disposed = true; return disposeFence; } });
  await Promise.resolve();
  assert.equal(disposed, true, 'candidate completing after invalidation is disposed');
  assert.equal(retired, false, 'retirement must include stale candidate disposal');
  finishDispose();
  await retirement;
  assert.equal(retired, true);
});

test('viewer color and GPU LOD snapshot use identical projection-view Float32 matrices', () => {
  const projection = mat4.create(), view = mat4.create();
  mat4.perspectiveZO(projection, Math.PI * 50 / 180, 1.37, 0.013, 243.2);
  mat4.lookAt(view, new Float32Array([4.75, 8.1, 12.3]), new Float32Array([0.1, -0.2, 0.4]), [0, 1, 0]);
  const colorClip = multiplyViewerHiZMatrices(projection, view);
  const frame = snapshotViewerHiZLodFrame({ timestampSeconds: 1, projectionFromView: projection, viewFromWorld: view,
    worldMatrices: [mat4.create()], localSpheres: [{ center: [0, 0, 0], radius: 1 }],
    verticalFovRadians: Math.PI * 50 / 180, viewportHeightPixels: 720, nearPlane: 0.013, pixelTolerance: 2 });
  assert.deepEqual([...colorClip], [...frame.clipFromWorld]);
});

test('unsupported render gate does not create a GPU owner', async () => {
  let builds = 0;
  const identity = new Float32Array(16);
  const context: any = { read: () => ({ device: {}, view: identity, projection: identity, viewProjection: identity,
    radius: 1, postBlocked: false, gate: { directPath: false, staticScene: true, opaqueMaterials: true },
    width: 1, height: 1, drawItems: [] }), setStatus() {}, setLodStatus() {} };
  const factories: any = { createOwner() { builds += 1; } };
  const controller = createViewerHiZLodController(context, factories);
  assert.equal(await controller.render(0), false);
  assert.equal(builds, 0);
});
