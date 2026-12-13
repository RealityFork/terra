import { parseGLB } from '../src/terra/gltf/glb.ts';
import { parseStaticGLB } from '../src/terra/gltf/gltf-static-mesh.ts';
import type { GltfPatchGiPrimitiveInstance } from '../src/terra/gltf/gltf-patch-gi.ts';

/**
 * Selects the repository-authored opaque backing primitive from
 * public/terra-test-blend-animation.glb. The other two primitives are BLEND
 * layers and are deliberately excluded. The backing node is static at z=-0.9.
 */
export function prepareExistingBlendFixture(bytes: Uint8Array): GltfPatchGiPrimitiveInstance {
  const parsed = parseGLB(bytes);
  if (parsed.json.asset?.generator !== 'Terra animated BLEND sample generator') {
    throw new Error('Unexpected GLB provenance/generator; expected repository Terra BLEND fixture');
  }
  const json = parsed.json;
  const docMaterials = json.materials;
  const docMeshes = json.meshes;
  const docNodes = json.nodes;
  if (!Array.isArray(docMaterials) || !Array.isArray(docMeshes) || !Array.isArray(docNodes)) {
    throw new Error('GLB is missing expected materials, meshes, or nodes');
  }
  const docMaterial = docMaterials[0] as Record<string, unknown>;
  const pbr = docMaterial.pbrMetallicRoughness as Record<string, unknown> | undefined;
  if (docMaterial.alphaMode !== undefined && docMaterial.alphaMode !== 'OPAQUE') {
    throw new Error('Backing material must remain OPAQUE');
  }
  if ((docMaterial.extensions && Object.keys(docMaterial.extensions as object).length > 0) ||
      (pbr && ('baseColorTexture' in pbr || 'metallicRoughnessTexture' in pbr)) ||
      'normalTexture' in docMaterial || 'occlusionTexture' in docMaterial || 'emissiveTexture' in docMaterial) {
    throw new Error('Backing material unexpectedly gained textures or extensions');
  }
  const channels = (json.animations ?? []).flatMap((animation) =>
    ((animation as { channels?: Array<{ target?: { node?: number } }> }).channels ?? []));
  if (channels.some((channel) => channel.target?.node === 0)) {
    throw new Error('Backing node is animated; it cannot be treated as static');
  }

  const decoded = parseStaticGLB(bytes, {
    sceneHandling: 'external',
    animationHandling: 'external',
    textureHandling: 'external',
  });
  const primitive = decoded.primitives.find((item) => item.meshIndex === 0 && item.primitiveIndex === 0);
  const material = decoded.materials[0];
  if (!primitive || !material || primitive.materialIndex !== 0) {
    throw new Error('Could not decode the expected opaque backing primitive/material');
  }
  if (primitive.mode !== 4 || primitive.indices.length !== 6) {
    throw new Error('Backing geometry changed; expected a two-triangle list');
  }

  const node = docNodes[0] as { mesh?: number; translation?: number[] };
  if (node.mesh !== 0 || JSON.stringify(node.translation ?? []) !== JSON.stringify([0, 0, -0.9])) {
    throw new Error('Backing node transform changed; expected static translation [0, 0, -0.9]');
  }
  const worldMatrix = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, -0.9, 1];
  return {
    primitive,
    material,
    worldMatrix,
    isStatic: true,
    hasMaterialTextures: false,
    hasUnsupportedMaterialExtensions: false,
    hasSkin: false,
    hasMorphTargets: false,
    role: 'patch',
  };
}
