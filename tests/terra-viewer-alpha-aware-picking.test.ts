import assert from 'node:assert/strict';
import test from 'node:test';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import { parseStaticGLB } from '../src/terra/gltf/gltf-static-mesh.ts';
import { resolveGltfMaterialDescriptors, type GltfMaterialDescriptor } from '../src/terra/gltf/materials/gltf-materials.ts';
import {
  evaluateViewerAlphaPickCandidate,
  type ViewerCpuAlphaTexture,
} from '../src/terra/viewer/picking/viewer-alpha-aware-picking.ts';
import type { StaticPrimitive } from '../src/terra/gltf/gltf-static-mesh.ts';
import { createGltfTextureTransformGpuFixtureGlb } from './terra-gltf-texture-transform-gpu.browser.ts';

interface MutableTextureInfo {
  index: number;
  texCoord?: number;
  extensions?: Record<string, { offset?: number[]; rotation?: number; scale?: number[]; texCoord?: number }>;
}
interface MutableDocument extends Record<string, unknown> {
  materials: Array<{
    alphaMode?: string;
    alphaCutoff?: number;
    pbrMetallicRoughness: {
      baseColorFactor?: number[];
      baseColorTexture: MutableTextureInfo;
    };
  }>;
}

function parsedFixture(options: {
  readonly alphaMode?: 'MASK' | 'BLEND' | 'OPAQUE';
  readonly factorAlpha?: number;
  readonly cutoff?: number;
  readonly transformOffset?: readonly [number, number];
  readonly transformTexCoord?: number;
} = {}): { primitive: StaticPrimitive; material: GltfMaterialDescriptor } {
  const bytes = createGltfTextureTransformGpuFixtureGlb();
  const parsed = parseGLB(bytes);
  const document = parsed.json as MutableDocument;
  const sourceMaterial = document.materials[0]!;
  sourceMaterial.alphaMode = options.alphaMode ?? 'MASK';
  sourceMaterial.alphaCutoff = options.cutoff ?? 0.5;
  sourceMaterial.pbrMetallicRoughness.baseColorFactor = [1, 1, 1, options.factorAlpha ?? 1];
  const info = sourceMaterial.pbrMetallicRoughness.baseColorTexture;
  const transform = info.extensions?.KHR_texture_transform;
  assert.ok(transform);
  if (options.transformOffset) transform.offset = [...options.transformOffset];
  if (options.transformTexCoord !== undefined) transform.texCoord = options.transformTexCoord;
  const descriptors = resolveGltfMaterialDescriptors(document, 1, { textureTransformHandling: 'external' });
  const mesh = parseStaticGLB(bytes, {
    textureHandling: 'external',
    textureTransformHandling: 'external',
  });
  assert.equal(mesh.primitives.length, 1);
  return { primitive: mesh.primitives[0]!, material: descriptors.materials[0]! };
}

function alphaPixels(): Uint8Array {
  const pixels = new Uint8Array(4 * 4 * 4);
  for (let pixel = 0; pixel < 16; pixel += 1) pixels[pixel * 4 + 3] = 0;
  pixels[3] = 200; // top-left texel; the GLB's first quad transforms to its center
  pixels[15] = 0; // top-right texel distinguishes repeat from clamp after offset
  return pixels;
}

function cpuTexture(overrides: Partial<ViewerCpuAlphaTexture> = {}): ViewerCpuAlphaTexture {
  return {
    textureIndex: 0,
    width: 4,
    height: 4,
    rgba: alphaPixels(),
    sampler: {
      source: { magFilter: 9728, minFilter: 9728, wrapS: 33071, wrapT: 33071 },
      effective: { magFilter: 9728, minFilter: 9728, wrapS: 33071, wrapT: 33071 },
    },
    ...overrides,
  };
}

const firstTriangle = Object.freeze({
  triangleIndex: 0,
  barycentric: Object.freeze([1 / 3, 1 / 3, 1 / 3] as const),
});

function evaluate(
  fixture: { primitive: StaticPrimitive; material: GltfMaterialDescriptor },
  texture: ViewerCpuAlphaTexture | null = cpuTexture(),
  primitive = fixture.primitive,
) {
  return evaluateViewerAlphaPickCandidate({
    primitive,
    material: fixture.material,
    candidate: firstTriangle,
    cpuTextures: texture ? new Map([[texture.textureIndex, texture]]) : new Map(),
  });
}

test('real parsed GLB MASK candidate multiplies factor and CPU texture alpha', () => {
  const fixture = parsedFixture({ factorAlpha: 1 });
  assert.equal(fixture.material.parameters.alphaMode, 'MASK');
  assert.equal(fixture.material.textures.baseColor?.texCoord, 1);
  assert.equal(fixture.material.textures.baseColor?.textureTransform?.transformed, true);
  const hit = evaluate(fixture);
  assert.equal(hit.state, 'hit');
  if (hit.state === 'hit') assert.equal(hit.alpha, 200 / 255);

  const factorMiss = evaluate(parsedFixture({ factorAlpha: 0.5 }));
  assert.equal(factorMiss.state, 'miss');
  if (factorMiss.state === 'miss') {
    assert.ok(factorMiss.alpha < factorMiss.alphaCutoff);
    assert.match(factorMiss.reason, /below MASK alphaCutoff/);
  }
});

test('parsed KHR_texture_transform and sampler wrap mode affect the CPU mask sample', () => {
  const fixture = parsedFixture({ transformOffset: [1, 0] });
  const clamped = evaluate(fixture, cpuTexture());
  assert.equal(clamped.state, 'miss', 'clamp-to-edge reaches transparent top-right texel');
  const repeated = evaluate(fixture, cpuTexture({
    sampler: {
      source: { magFilter: 9728, minFilter: 9728, wrapS: 10497, wrapT: 33071 },
      effective: { magFilter: 9728, minFilter: 9728, wrapS: 10497, wrapT: 33071 },
    },
  }));
  assert.equal(repeated.state, 'hit', 'repeat wraps transformed U back to the opaque top-left texel');
});

test('linear sampler interpolation and mirrored-repeat edge addressing match the supported CPU subset', () => {
  const fixture = parsedFixture({ transformOffset: [0.225, 0.05], cutoff: 0.4999999992549418 });
  const pixels = alphaPixels();
  pixels[3] = 0;
  pixels[7] = 255;
  const linear = evaluate(fixture, cpuTexture({
    rgba: pixels,
    sampler: {
      source: { magFilter: 9729, minFilter: 9729, wrapS: 33071, wrapT: 33071 },
      effective: { magFilter: 9729, minFilter: 9729, wrapS: 33071, wrapT: 33071 },
    },
  }));
  assert.equal(linear.state, 'hit', 'a linear sample equal to alphaCutoff remains included');
  if (linear.state === 'hit') {
    assert.equal(linear.alpha, linear.alphaCutoff);
    assert.ok(Math.abs(linear.alpha - 0.5) < 1e-8);
  }

  const mirrored = evaluate(
    parsedFixture({ transformOffset: [1, 0] }),
    cpuTexture({
      sampler: {
        source: { magFilter: 9728, minFilter: 9728, wrapS: 33648, wrapT: 33071 },
        effective: { magFilter: 9728, minFilter: 9728, wrapS: 33648, wrapT: 33071 },
      },
    }),
  );
  assert.equal(mirrored.state, 'miss', 'mirror-repeat reflects an out-of-range coordinate onto transparent edge texel');
});

test('COLOR_0 alpha is barycentrically interpolated and multiplied with texture alpha', () => {
  const fixture = parsedFixture();
  const colorValues = new Float64Array(fixture.primitive.positions.length / 3 * 4);
  for (let vertex = 0; vertex < colorValues.length / 4; vertex += 1) {
    colorValues.set([1, 1, 1, vertex < 3 ? 0.1 : 1], vertex * 4);
  }
  const withVertexAlpha: StaticPrimitive = {
    ...fixture.primitive,
    attributes: {
      ...fixture.primitive.attributes,
      COLOR_0: {
        values: colorValues,
        count: colorValues.length / 4,
        componentsPerElement: 4,
        componentType: 5126,
        normalized: false,
      },
    },
  };
  const lowVertexAlpha = evaluate(fixture, cpuTexture(), withVertexAlpha);
  assert.equal(lowVertexAlpha.state, 'miss');
  for (let vertex = 0; vertex < colorValues.length / 4; vertex += 1) {
    colorValues.set([1, 1, 1, 1], vertex * 4);
  }
  const highVertexAlpha = evaluate(fixture, cpuTexture(), withVertexAlpha);
  assert.equal(highVertexAlpha.state, 'hit');
});

test('missing pixels, unavailable UV sets, mipmapped samplers and BLEND fail closed explicitly', () => {
  const fixture = parsedFixture();
  const missingPixels = evaluate(fixture, null);
  assert.equal(missingPixels.state, 'unsupported');
  if (missingPixels.state === 'unsupported') assert.match(missingPixels.reason, /pixels are unavailable/);

  const missingUv = parsedFixture({ transformTexCoord: 2 });
  const noUvStream = evaluate(missingUv);
  assert.equal(noUvStream.state, 'unsupported');
  if (noUvStream.state === 'unsupported') assert.match(noUvStream.reason, /TEXCOORD_2/);

  const mipmapped = evaluate(fixture, cpuTexture({
    sampler: {
      source: { magFilter: 9729, minFilter: 9987, wrapS: 33071, wrapT: 33071 },
      effective: { magFilter: 9729, minFilter: 9987, wrapS: 33071, wrapT: 33071 },
    },
  }));
  assert.equal(mipmapped.state, 'unsupported');
  if (mipmapped.state === 'unsupported') assert.match(mipmapped.reason, /matching explicit nearest\/linear/);

  const blend = evaluate(parsedFixture({ alphaMode: 'BLEND' }));
  assert.equal(blend.state, 'unsupported');
  if (blend.state === 'unsupported') assert.match(blend.reason, /compositing threshold/);
});

test('OPAQUE ignores alpha and malformed geometric candidates fail closed', () => {
  assert.equal(evaluate(parsedFixture({ alphaMode: 'OPAQUE' }), undefined).state, 'hit');
  const fixture = parsedFixture();
  const invalid = evaluate(fixture, cpuTexture(), {
    ...fixture.primitive,
    indices: new Uint32Array([999, 999, 999]),
  });
  assert.equal(invalid.state, 'unsupported');
});
