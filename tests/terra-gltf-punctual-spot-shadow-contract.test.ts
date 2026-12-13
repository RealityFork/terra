import test from 'node:test';
import assert from 'node:assert/strict';
import { buildTerraPunctualLightDemoGlb } from './support/terra/fixtures/gltf-punctual-light-demo-fixture.ts';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import { importGltfScene } from '../src/terra/gltf/gltf-scene.ts';
import { KHR_LIGHTS_PUNCTUAL, parseGltfPunctualLights } from '../src/terra/gltf/lighting/gltf-punctual-lights.ts';
import { adaptGltfPunctualLights } from '../src/terra/gltf/lighting/gltf-punctual-light-adapter.ts';
import { evaluateGltfPunctualPbrDirectSum } from '../src/terra/gltf/lighting/gltf-punctual-pbr.ts';
import {
  createTerraPunctualSpotShadowMap,
  evaluateTerraGltfPunctualPbrSpotShadowDirectSum,
  evaluateTerraSpotShadowDepthTap,
  prepareTerraPunctualSpotShadowFrame,
  projectTerraSpotShadowPoint,
  resolveTerraPunctualSpotShadowFrame,
  TERRA_PUNCTUAL_SPOT_SHADOW_WGSL,
  type TerraSpotShadowFrameInput,
} from '../src/terra/gltf/lighting/gltf-punctual-spot-shadow.ts';

const glb = buildTerraPunctualLightDemoGlb();
const document = parseGLB(glb).json;
const scene = importGltfScene(document, undefined, { externalExtensions: [KHR_LIGHTS_PUNCTUAL] });
const matrices = Array.from(
  { length: (document.nodes as unknown[]).length },
  (_, index) => scene.getNode(index)?.worldMatrix,
);
const makeInput = (overrides: Partial<TerraSpotShadowFrameInput> = {}): TerraSpotShadowFrameInput => ({
  document,
  worldMatrices: matrices,
  sceneGeneration: 7,
  frameVersion: 42,
  lightIndex: 2,
  nodeIndex: 4,
  ...overrides,
});

test('perspective spot projection maps interior cone points correctly and rejects outside points', () => {
  const frame = prepareTerraPunctualSpotShadowFrame(makeInput());
  const d = frame.emissionDirection;
  const rightLength = Math.hypot(d[2], d[0]);
  const right: readonly [number, number, number] = [-d[2] / rightLength, 0, d[0] / rightLength];
  const distance = (frame.nearPlane + frame.farPlane) * 0.5;
  const edgeDistance = distance * Math.tan(frame.outerConeAngle);
  const point = (scale: number): readonly [number, number, number] => [
    frame.position[0] + d[0] * distance + right[0] * edgeDistance * scale,
    frame.position[1] + d[1] * distance + right[1] * edgeDistance * scale,
    frame.position[2] + d[2] * distance + right[2] * edgeDistance * scale,
  ];
  const interior = projectTerraSpotShadowPoint(frame, point(0.999));
  assert.ok(interior, 'point just inside the outer cone must project');
  assert.ok(Math.abs(interior[0] - 0.9995) < 2e-5);
  // Float32 clip-matrix rounding may conservatively classify the mathematical
  // exact edge as outside; either way, no point beyond the fitted viewport leaks in.
  const exactEdge = projectTerraSpotShadowPoint(frame, point(1));
  if (exactEdge) assert.ok(Math.abs(exactEdge[0] - 1) < 2e-5);
  assert.equal(projectTerraSpotShadowPoint(frame, point(1.001)), null, 'outside the cone must fail open');
});

test('near-plane outside points fail open consistently with the forward-Z shader', () => {
  const frame = prepareTerraPunctualSpotShadowFrame(makeInput());
  const scale = 0.999997;
  const point = frame.position.map((component, axis) =>
    component + frame.emissionDirection[axis]! * frame.nearPlane * scale,
  ) as [number, number, number];
  assert.equal(projectTerraSpotShadowPoint(frame, point), null);
});

test('forward-Z depth compare has explicit equality and receiver-bias boundaries', () => {
  assert.equal(evaluateTerraSpotShadowDepthTap(0.5, 0.5, 0), 1);
  assert.equal(evaluateTerraSpotShadowDepthTap(0.502, 0.5, 0.002), 1);
  assert.equal(evaluateTerraSpotShadowDepthTap(0.5021, 0.5, 0.002), 0);
  assert.equal(evaluateTerraSpotShadowDepthTap(0, 1, 0), 1);
  assert.equal(evaluateTerraSpotShadowDepthTap(1, 0, 0), 0);
});

function pcfReference(
  depth: Float32Array,
  width: number,
  height: number,
  x: number,
  y: number,
  reference: number,
  bias: number,
  radius: number,
): number {
  let visible = 0;
  let taps = 0;
  for (let oy = -radius; oy <= radius; oy += 1) {
    for (let ox = -radius; ox <= radius; ox += 1) {
      const tx = x + ox;
      const ty = y + oy;
      visible += tx < 0 || tx >= width || ty < 0 || ty >= height
        ? 1
        : evaluateTerraSpotShadowDepthTap(reference, depth[ty * width + tx]!, bias);
      taps += 1;
    }
  }
  return visible / taps;
}

test('PCF CPU oracle treats taps outside the depth map as lit and preserves radius counts', () => {
  const oneShadowedTexel = new Float32Array([0.4]);
  assert.equal(pcfReference(oneShadowedTexel, 1, 1, 0, 0, 0.6, 0, 0), 0);
  assert.ok(Math.abs(pcfReference(oneShadowedTexel, 1, 1, 0, 0, 0.6, 0, 1) - 8 / 9) < 1e-7);
  assert.ok(Math.abs(pcfReference(oneShadowedTexel, 1, 1, 0, 0, 0.6, 0, 2) - 24 / 25) < 1e-7);
  assert.match(TERRA_PUNCTUAL_SPOT_SHADOW_WGSL, /for \(var y=-2; y<=2; y\+=1\)/);
  assert.match(TERRA_PUNCTUAL_SPOT_SHADOW_WGSL, /visible\+=1\.0;/);
  assert.match(TERRA_PUNCTUAL_SPOT_SHADOW_WGSL, /textureLoad\(terraSpotShadowDepth/);
  assert.match(TERRA_PUNCTUAL_SPOT_SHADOW_WGSL, /ndc\.z-bias<=stored/);
});

test('stale shadow identity disables only the selected spot visibility callback', () => {
  const current = makeInput();
  const prepared = prepareTerraPunctualSpotShadowFrame(current);
  const stale = resolveTerraPunctualSpotShadowFrame(prepared, makeInput({ frameVersion: 43 }));
  assert.equal(stale.enabled, false);
  const lights = adaptGltfPunctualLights(document, matrices);
  const point = [0.2, 0.1, 0.3] as const;
  const normal = [0, 1, 0] as const;
  const view = [0, 0, 1] as const;
  const material = { baseColor: [0.7, 0.6, 0.5] as const, metallic: 0.1, roughness: 0.6 };
  const callbackIndices: number[] = [];
  const staleResult = evaluateTerraGltfPunctualPbrSpotShadowDirectSum(
    lights, point, normal, view, material, stale,
    (index) => { callbackIndices.push(index); return 0; },
  );
  const directResult = evaluateGltfPunctualPbrDirectSum(lights, point, normal, view, material);
  assert.deepEqual(callbackIndices, [], 'stale map must not be sampled or rebound to another source');
  for (let channel = 0; channel < 3; channel += 1) {
    assert.ok(Math.abs(staleResult[channel]! - directResult[channel]!) < 2e-6);
  }

  const wrongNode = resolveTerraPunctualSpotShadowFrame(prepared, makeInput({ nodeIndex: 3 }));
  assert.equal(wrongNode.enabled, false);
  assert.match(wrongNode.reason ?? '', /key mismatch/);
});

test('selected light identity stays tied to the parsed node binding', () => {
  const bindings = parseGltfPunctualLights(document).nodeBindings;
  assert.equal(bindings[2]!.nodeIndex, 4);
  assert.throws(
    () => prepareTerraPunctualSpotShadowFrame(makeInput({ nodeIndex: 3 })),
    /not the requested spot light node/,
  );
});

function allocationDevice(options: {
  readonly throwOnPush?: number;
  readonly throwOnPop?: number;
  readonly deferPops?: boolean;
} = {}) {
  let loseDevice!: (value: GPUDeviceLostInfo) => void;
  const lost = new Promise<GPUDeviceLostInfo>(resolve => { loseDevice = resolve; });
  const popResolutions: ((value: GPUError | null) => void)[] = [];
  const events: string[] = [];
  const textures: { createView(options?: GPUTextureViewDescriptor): GPUTextureView; destroy(): void }[] = [];
  let pushCount = 0;
  let popCount = 0;
  const device = {
    limits: { maxTextureDimension2D: 4096, maxTextureArrayLayers: 256 },
    lost,
    queue: { onSubmittedWorkDone: async () => {} },
    pushErrorScope(filter: string) {
      pushCount += 1;
      events.push('push:' + filter);
      if (options.throwOnPush === pushCount) throw new Error('injected push failure ' + pushCount);
    },
    popErrorScope() {
      popCount += 1;
      events.push('pop:' + popCount);
      if (options.throwOnPop === popCount) throw new Error('injected synchronous pop failure');
      if (options.deferPops) return new Promise<GPUError | null>(resolve => popResolutions.push(resolve));
      return Promise.resolve(null);
    },
    createTexture() {
      const texture = {
        createView: () => ({} as GPUTextureView),
        destroy() { events.push('destroy'); },
      };
      textures.push(texture);
      events.push('createTexture');
      return texture;
    },
  } as unknown as GPUDevice;
  return {
    device,
    events,
    textures,
    get pushCount() { return pushCount; },
    get popCount() { return popCount; },
    lose() { loseDevice({ reason: 'unknown', message: 'injected loss' } as GPUDeviceLostInfo); },
    resolvePops() { for (const resolve of popResolutions.splice(0)) resolve(null); },
  };
}

test('allocation unwinds an already-pushed validation scope when the OOM push throws synchronously', async () => {
  const mock = allocationDevice({ throwOnPush: 2 });
  await assert.rejects(createTerraPunctualSpotShadowMap(mock.device, 16, 16), /allocation failed/);
  assert.deepEqual(mock.events, ['push:validation', 'push:out-of-memory', 'pop:1']);
  assert.equal(mock.textures.length, 0);
});

test('synchronous popErrorScope failure is collected and the allocated depth texture is destroyed', async () => {
  const mock = allocationDevice({ throwOnPop: 1 });
  await assert.rejects(createTerraPunctualSpotShadowMap(mock.device, 16, 16), /allocation failed/);
  assert.equal(mock.pushCount, 2);
  assert.equal(mock.popCount, 2, 'both scopes must be logically unwound after one synchronous pop throw');
  assert.equal(mock.textures.length, 1);
  assert.equal(mock.events.filter(event => event === 'destroy').length, 1);
});

test('device loss while allocation scopes are pending destroys the candidate and rejects creation', async () => {
  const mock = allocationDevice({ deferPops: true });
  const pending = createTerraPunctualSpotShadowMap(mock.device, 16, 16);
  assert.equal(mock.popCount, 2);
  assert.equal(mock.textures.length, 1);
  mock.lose();
  mock.resolvePops();
  await assert.rejects(pending, /device lost/);
  assert.equal(mock.events.filter(event => event === 'destroy').length, 1);
});
