import assert from 'node:assert/strict';
import test from 'node:test';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import {
  KHR_MATERIALS_CLEARCOAT,
  resolveGltfClearcoatMaterialDescriptors,
  type GltfClearcoatMaterialDescriptor,
} from '../src/terra/gltf/materials/gltf-clearcoat-materials.ts';
import {
  GltfClearcoatGpuInputError,
  prepareGltfClearcoatGpuMaterialInputs,
} from '../src/terra/gltf/materials/gltf-clearcoat-gpu-input.ts';

function glbJson(document: Record<string, unknown>): Uint8Array {
  const json = new TextEncoder().encode(JSON.stringify(document));
  const jsonLength = Math.ceil(json.byteLength / 4) * 4;
  const totalLength = 20 + jsonLength;
  const bytes = new Uint8Array(totalLength);
  const view = new DataView(bytes.buffer);
  view.setUint32(0, 0x46546c67, true);
  view.setUint32(4, 2, true);
  view.setUint32(8, totalLength, true);
  view.setUint32(12, jsonLength, true);
  view.setUint32(16, 0x4e4f534a, true);
  bytes.fill(0x20, 20, totalLength);
  bytes.set(json, 20);
  return bytes;
}

function extensionDescriptor(overrides: Partial<GltfClearcoatMaterialDescriptor> = {}): GltfClearcoatMaterialDescriptor {
  return {
    sourceIndex: 0,
    clearcoatFactor: 0.5,
    clearcoatRoughnessFactor: 0.25,
    clearcoatTexture: { index: 0, texCoord: 0, colorSpace: 'linear' },
    clearcoatRoughnessTexture: { index: 1, texCoord: 0, colorSpace: 'linear' },
    clearcoatNormalTexture: { index: 2, texCoord: 0, colorSpace: 'linear', scale: 0.75 },
    ...overrides,
  };
}

test('real GLB JSON material refs become channel-aware, ABI-neutral GPU inputs', () => {
  const json = {
    asset: { version: '2.0' },
    extensionsUsed: [KHR_MATERIALS_CLEARCOAT],
    textures: [{}, {}, {}],
    materials: [{
      extensions: {
        [KHR_MATERIALS_CLEARCOAT]: {
          clearcoatFactor: 0.8,
          clearcoatTexture: { index: 0 },
          clearcoatRoughnessFactor: 0.3,
          clearcoatRoughnessTexture: { index: 1, texCoord: 0 },
          clearcoatNormalTexture: { index: 2, scale: 0.6 },
        },
      },
    }],
  };
  const parsedGlb = parseGLB(glbJson(json));
  const descriptors = resolveGltfClearcoatMaterialDescriptors(parsedGlb.json);
  const gpu = prepareGltfClearcoatGpuMaterialInputs(descriptors.materials[0]!, 3);

  assert.deepEqual(gpu.uniforms, {
    clearcoatFactor: Math.fround(0.8),
    clearcoatRoughnessFactor: Math.fround(0.3),
    clearcoatNormalScale: Math.fround(0.6),
  });
  assert.deepEqual(gpu.textures, {
    clearcoat: { textureIndex: 0, texCoord: 0, colorSpace: 'linear', channel: 'r' },
    roughness: { textureIndex: 1, texCoord: 0, colorSpace: 'linear', channel: 'g' },
    normal: { textureIndex: 2, texCoord: 0, colorSpace: 'linear', channel: 'rgb', scale: Math.fround(0.6) },
  });
  assert.deepEqual(gpu.missingTextureChannelDefaults, {
    clearcoatR: 1,
    clearcoatRoughnessG: 1,
  });
  assert.equal(gpu.sourceIndex, 0);
});

test('defaults preserve absent textures as null and neutral channel samples as one', () => {
  const descriptors = resolveGltfClearcoatMaterialDescriptors({
    materials: [{}],
    textures: [],
  });
  const gpu = prepareGltfClearcoatGpuMaterialInputs(descriptors.materials[0]!, 0);
  assert.deepEqual(gpu.uniforms, {
    clearcoatFactor: 0,
    clearcoatRoughnessFactor: 0,
    clearcoatNormalScale: 1,
  });
  assert.deepEqual(gpu.textures, { clearcoat: null, roughness: null, normal: null });
  assert.deepEqual(gpu.missingTextureChannelDefaults, { clearcoatR: 1, clearcoatRoughnessG: 1 });
});

test('rejects values not representable as finite Float32 GPU inputs', () => {
  assert.throws(
    () => prepareGltfClearcoatGpuMaterialInputs(extensionDescriptor({
      clearcoatNormalTexture: { index: 2, texCoord: 0, colorSpace: 'linear', scale: 1e100 },
    }), 3),
    /scale is outside finite Float32 range/,
  );
  assert.throws(
    () => prepareGltfClearcoatGpuMaterialInputs(extensionDescriptor({
      clearcoatFactor: Number.NaN,
    }), 3),
    /clearcoatFactor must be finite and in \[0, 1\]/,
  );
  assert.throws(
    () => prepareGltfClearcoatGpuMaterialInputs(extensionDescriptor({
      clearcoatRoughnessFactor: 1.001,
    }), 3),
    /clearcoatRoughnessFactor must be finite and in \[0, 1\]/,
  );
});

test('validates binding indices, texCoord and linear texture semantics before returning bindings', () => {
  assert.throws(
    () => prepareGltfClearcoatGpuMaterialInputs(extensionDescriptor({
      clearcoatTexture: { index: 3, texCoord: 0, colorSpace: 'linear' },
    }), 3),
    /index is outside the available texture array/,
  );
  assert.throws(
    () => prepareGltfClearcoatGpuMaterialInputs(extensionDescriptor({
      clearcoatRoughnessTexture: { index: 1, texCoord: 1 as 0, colorSpace: 'linear' },
    }), 3),
    /texCoord is unsupported/,
  );
  assert.throws(
    () => prepareGltfClearcoatGpuMaterialInputs(extensionDescriptor({
      clearcoatNormalTexture: { index: 2, texCoord: 0, colorSpace: 'srgb' as 'linear', scale: 1 },
    }), 3),
    /colorSpace must be linear/,
  );
  assert.throws(
    () => prepareGltfClearcoatGpuMaterialInputs(extensionDescriptor(), -1),
    /textureCount must be a non-negative safe integer/,
  );
});

test('outputs immutable neutral records rather than pretending to allocate GPU bindings', () => {
  const gpu = prepareGltfClearcoatGpuMaterialInputs(extensionDescriptor(), 3);
  assert.ok(Object.isFrozen(gpu));
  assert.ok(Object.isFrozen(gpu.uniforms));
  assert.ok(Object.isFrozen(gpu.textures));
  assert.ok(Object.isFrozen(gpu.textures.clearcoat));
  assert.equal('buffer' in (gpu as unknown as Record<string, unknown>), false);
  assert.equal('bindGroup' in (gpu as unknown as Record<string, unknown>), false);
});
