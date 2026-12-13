import { parseGLB } from '../../../../src/terra/gltf/glb.ts';
import { KHR_TEXTURE_TRANSFORM } from '../../../../src/terra/gltf/materials/gltf-texture-transform.ts';
import { buildViewerPbrTextureUvFixtureGlb } from './viewer-pbr-texture-uv-fixture.ts';

export interface ViewerNormalOcclusionTextureUvFixtureOptions {
  readonly alphaMode?: 'OPAQUE' | 'MASK' | 'BLEND';
  readonly unlit?: boolean;
  readonly metallicRoughnessUv1?: boolean;
  readonly normalUv1?: boolean;
  readonly occlusionUv1?: boolean;
}

function align4(value: number): number {
  return Math.ceil(value / 4) * 4;
}

/**
 * Build a self-contained GLB with embedded MR/emissive/normal/occlusion images,
 * different UV0/UV1 coordinates, and independent normal/occlusion KHR transforms.
 * Each slot can independently override its core selector to UV0 or UV1.
 */
export function buildViewerNormalOcclusionTextureUvFixtureGlb(
  options: ViewerNormalOcclusionTextureUvFixtureOptions = {},
): Uint8Array {
  const source = parseGLB(buildViewerPbrTextureUvFixtureGlb({ metallicRoughnessTexCoord: options.metallicRoughnessUv1 ? 1 : 0 }));
  if (!source.bin) throw new Error('source texture fixture has no BIN chunk');
  const document = structuredClone(source.json) as Record<string, any>;
  const material = document.materials?.[0];
  if (!material || typeof material !== 'object') throw new Error('source texture fixture has no material');
  document.extensionsUsed = [...new Set([
    ...(Array.isArray(document.extensionsUsed) ? document.extensionsUsed : []),
    KHR_TEXTURE_TRANSFORM,
    ...(options.unlit ? ['KHR_materials_unlit'] : []),
  ])];
  if (options.alphaMode !== undefined) material.alphaMode = options.alphaMode;
  if (options.unlit) {
    material.extensions = {
      ...(material.extensions && typeof material.extensions === 'object' ? material.extensions : {}),
      KHR_materials_unlit: {},
    };
  }
  material.normalTexture = {
    index: 1,
    texCoord: options.normalUv1 ? 0 : 1,
    scale: 0.8,
    extensions: {
      [KHR_TEXTURE_TRANSFORM]: {
        texCoord: options.normalUv1 ? 1 : 0,
        offset: [0.25, -0.5],
        rotation: Math.PI / 6,
        scale: [1.5, 0.75],
      },
    },
  };
  material.occlusionTexture = {
    index: 0,
    texCoord: options.occlusionUv1 ? 0 : 1,
    strength: 0.65,
    extensions: {
      [KHR_TEXTURE_TRANSFORM]: {
        texCoord: options.occlusionUv1 ? 1 : 0,
        offset: [-0.125, 0.375],
        rotation: -Math.PI / 4,
        scale: [0.5, 1.25],
      },
    },
  };

  const bin = new Uint8Array(source.bin);
  const json = new TextEncoder().encode(JSON.stringify(document));
  const jsonLength = align4(json.byteLength);
  const binLength = align4(bin.byteLength);
  const totalLength = 12 + 8 + jsonLength + 8 + binLength;
  const output = new Uint8Array(totalLength);
  const view = new DataView(output.buffer);
  view.setUint32(0, 0x46546c67, true);
  view.setUint32(4, 2, true);
  view.setUint32(8, totalLength, true);
  view.setUint32(12, jsonLength, true);
  view.setUint32(16, 0x4e4f534a, true);
  output.fill(0x20, 20, 20 + jsonLength);
  output.set(json, 20);
  const binHeader = 20 + jsonLength;
  view.setUint32(binHeader, binLength, true);
  view.setUint32(binHeader + 4, 0x004e4942, true);
  output.set(bin, binHeader + 8);
  return output;
}
