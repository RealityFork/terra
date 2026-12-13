import { parseGLB } from '../../gltf/glb.ts';
import type { CursorRayInput } from '../../interaction/cursor-ray.ts';
import type { StaticSceneGLB } from '../../gltf/gltf-static-scene.ts';
import type { StaticPrimitive } from '../../gltf/gltf-static-mesh.ts';
import type { GltfMaterialDescriptors, GltfMaterialDocument } from '../../gltf/materials/gltf-materials.ts';
import type { GltfImageDocument } from '../../gltf/gltf-images.ts';
import { determinant3x3 } from '../../geometry/normal-transform.ts';
import { ViewerAlphaAwareScenePicker, type ViewerAlphaAwareScenePickerOptions } from '../../viewer/picking/viewer-alpha-aware-scene-picker.ts';

export const STATIC_ALPHA_PICK_SOURCE_BYTES = 16 * 1024 * 1024;
export const STATIC_ALPHA_PICK_BVH_BYTES = 32 * 1024 * 1024;
export const STATIC_ALPHA_PICK_PIXELS = 4 * 1024 * 1024;

type Instance = StaticSceneGLB['scene']['meshInstances'][number];
interface Draw {
  readonly primitive: StaticPrimitive; readonly meshIndex: number; readonly primitiveIndex: number;
  readonly doubleSided: boolean; readonly instance: Instance;
}
export type TerraStaticAlphaPickResult =
  | { readonly state: 'hit'; readonly hit: {
      readonly instanceIndex: number; readonly nodeIndex: number; readonly meshIndex: number;
      readonly primitiveIndex: number; readonly triangleIndex: number; readonly distance: number;
      readonly point: readonly [number, number, number]; readonly barycentric: readonly [number, number, number];
      readonly alpha: number; readonly alphaCutoff: number;
    } }
  | { readonly state: 'miss' }
  | { readonly state: 'unsupported'; readonly reason: string };

/** Owns a bounded, lazily built BVH and CPU image cache for one immutable static scene. */
export function createStaticAlphaPickingOwner(input: {
  readonly source: Uint8Array;
  readonly scene: StaticSceneGLB['scene'];
  readonly materials: GltfMaterialDescriptors;
  readonly draws: readonly Draw[];
}, textureDecode?: ViewerAlphaAwareScenePickerOptions['textureDecode']) {
  if (input.source.byteLength > STATIC_ALPHA_PICK_SOURCE_BYTES) throw new RangeError('Alpha picking source exceeds its 16 MiB CPU budget');
  const glb = parseGLB(input.source);
  const instanceIndices = new Map(input.scene.meshInstances.map((instance, index) => [instance, index]));
  const metadata = new Map<string, { instanceIndex: number; nodeIndex: number; meshIndex: number; primitiveIndex: number }>();
  const objects = input.draws.map((draw, index) => {
    const id = String(index).padStart(8, '0');
    const instanceIndex = instanceIndices.get(draw.instance);
    if (instanceIndex === undefined) throw new Error('Alpha picking draw references an unknown instance');
    const material = draw.primitive.materialIndex === undefined ? input.materials.defaultMaterial : input.materials.materials[draw.primitive.materialIndex];
    if (!material) throw new Error('Alpha picking draw has no material descriptor');
    const matrix = draw.instance.node.worldMatrix;
    metadata.set(id, { instanceIndex, nodeIndex: draw.instance.nodeIndex, meshIndex: draw.meshIndex, primitiveIndex: draw.primitiveIndex });
    return { id, geometryKey: draw.primitive, primitive: draw.primitive, material,
      positions: draw.primitive.positions, indices: draw.primitive.indices, worldMatrix: matrix,
      doubleSided: draw.doubleSided, frontFace: determinant3x3(matrix) < 0 ? 'cw' as const : 'ccw' as const };
  });
  const picker = new ViewerAlphaAwareScenePicker({
    maxSceneBvhBytes: STATIC_ALPHA_PICK_BVH_BYTES,
    textureDecode: { ...textureDecode, maxImageBytes: STATIC_ALPHA_PICK_SOURCE_BYTES, maxTotalPixels: STATIC_ALPHA_PICK_PIXELS,
      maxPixelsPerImage: STATIC_ALPHA_PICK_PIXELS, textureTransformHandling: 'external' },
  });
  picker.replaceScene({ document: glb.json as unknown as GltfImageDocument & GltfMaterialDocument,
    buffers: glb.bin ? [glb.bin] : [], objects });
  let disposed = false;
  return {
    async pick(request: CursorRayInput): Promise<TerraStaticAlphaPickResult> {
      if (disposed) return { state: 'unsupported', reason: 'Alpha picking scene is retired' };
      const result = await picker.pick(request);
      if (disposed) return { state: 'unsupported', reason: 'Alpha picking scene is retired' };
      if (result.state !== 'hit') return result.state === 'miss' ? { state: 'miss' } : { state: 'unsupported', reason: result.reason };
      const draw = metadata.get(result.hit.instanceId);
      if (!draw) return { state: 'unsupported', reason: 'Alpha picking returned unknown draw identity' };
      return { state: 'hit', hit: { ...draw, triangleIndex: result.hit.triangleIndex, distance: result.hit.distance,
        point: result.hit.point, barycentric: result.hit.barycentric, alpha: result.hit.alpha, alphaCutoff: result.hit.alphaCutoff } };
    },
    dispose() { if (!disposed) { disposed = true; picker.dispose(); metadata.clear(); } },
  };
}
