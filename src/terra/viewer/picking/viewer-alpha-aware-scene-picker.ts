import type { CursorRayInput } from '../../interaction/cursor-ray.ts';
import type { GltfImageDocument } from '../../gltf/gltf-images.ts';
import type { GltfMaterialDocument, GltfMaterialDescriptor } from '../../gltf/materials/gltf-materials.ts';
import type { StaticPrimitive } from '../../gltf/gltf-static-mesh.ts';
import { ViewerBvhPicker, type ViewerBvhPickObject, type ViewerBvhPickerLimits } from './viewer-bvh-picker.ts';
import {
  pickViewerAlphaAwareBvhScene,
  type ViewerAlphaBvhScenePickResult,
  type ViewerAlphaBvhPickInstance,
} from './viewer-alpha-aware-bvh-picking.ts';
import {
  decodeViewerAlphaPickTextures,
  type ViewerAlphaPickTextureDecodeOptions,
  type ViewerAlphaPickTextureSet,
} from './viewer-alpha-pick-textures.ts';

export interface ViewerAlphaAwareScenePickObject extends ViewerBvhPickObject {
  readonly primitive: StaticPrimitive;
  readonly material: GltfMaterialDescriptor;
}

export interface ViewerAlphaAwareScenePickerScene {
  /** Keep the parsed document/buffers immutable until this scene is replaced. */
  readonly document: GltfImageDocument & GltfMaterialDocument;
  readonly buffers: readonly Uint8Array[];
  /** Only objects in the currently selected scene belong here. */
  readonly objects: readonly ViewerAlphaAwareScenePickObject[];
}

export interface ViewerAlphaAwareScenePickerOptions extends ViewerBvhPickerLimits {
  /** Scene-wide caps counted once per geometryKey before any BVH is built. */
  readonly maxSceneVertices?: number;
  readonly maxSceneTriangles?: number;
  /** Estimated retained BVH bytes, including copied arrays and bounded node overhead. */
  readonly maxSceneBvhBytes?: number;
  readonly textureDecode?: ViewerAlphaPickTextureDecodeOptions;
  readonly maxAlphaCandidateTests?: number;
}

export type ViewerAlphaAwareScenePickResult =
  | ViewerAlphaBvhScenePickResult
  | { readonly state: 'unsupported'; readonly reason: string; readonly instanceId?: string };

interface PendingDecode {
  readonly generation: number;
  readonly promise: Promise<ViewerAlphaPickTextureSet | undefined>;
}

function unsupported(reason: string, instanceId?: string): ViewerAlphaAwareScenePickResult {
  return Object.freeze({
    state: 'unsupported',
    reason,
    ...(instanceId === undefined ? {} : { instanceId }),
  });
}

/**
 * Scene-owned async coordinator for CPU alpha picking. BVHs are built lazily and
 * shared by the same geometryKey; base-color PNG/JPEG pixels are decoded lazily
 * once per scene and retained only until replaceScene()/dispose(). Decode work is
 * serialized across scene generations to bound peak CPU image memory. Stale decode
 * results are disposed and can never be committed to the replacement scene.
 *
 * Scene documents, primitive arrays, and buffer bytes are caller-owned immutable
 * snapshots for the lifetime of a scene. Update worldMatrix values in place for
 * ordinary transform changes; replace the scene or invalidate a geometry key after
 * geometry data changes. This class is standalone and does not change viewer wiring.
 */
export class ViewerAlphaAwareScenePicker {
  private readonly bvhPicker: ViewerBvhPicker;
  private readonly textureDecodeOptions: ViewerAlphaPickTextureDecodeOptions;
  private readonly maxAlphaCandidateTests: number | undefined;
  private readonly maxSceneVertices: number;
  private readonly maxSceneTriangles: number;
  private readonly maxSceneBvhBytes: number;
  private scene: ViewerAlphaAwareScenePickerScene | undefined;
  private generation = 0;
  private disposed = false;
  private textureSet: ViewerAlphaPickTextureSet | undefined;
  private textureLoad: PendingDecode | undefined;
  private textureFailure: string | undefined;
  private decodeLane: Promise<void> = Promise.resolve();

  constructor(options: ViewerAlphaAwareScenePickerOptions = {}) {
    this.bvhPicker = new ViewerBvhPicker({
      maxVertices: options.maxVertices,
      maxTriangles: options.maxTriangles,
    });
    this.textureDecodeOptions = options.textureDecode ?? {};
    this.maxAlphaCandidateTests = options.maxAlphaCandidateTests;
    this.maxSceneVertices = validatedLimit(options.maxSceneVertices ?? 500_000, 'maxSceneVertices');
    this.maxSceneTriangles = validatedLimit(options.maxSceneTriangles ?? 250_000, 'maxSceneTriangles');
    this.maxSceneBvhBytes = validatedLimit(options.maxSceneBvhBytes ?? 160 * 1024 * 1024, 'maxSceneBvhBytes');
  }

  get bvhBuildCount(): number {
    return this.bvhPicker.buildCount;
  }

  get cachedTextureCount(): number {
    return this.textureSet?.textures.size ?? 0;
  }

  get sceneGeneration(): number {
    return this.generation;
  }

  /** Replace the selected-scene snapshot, invalidating both BVHs and decoded pixels. */
  replaceScene(scene: ViewerAlphaAwareScenePickerScene): number {
    if (this.disposed) throw new Error('ViewerAlphaAwareScenePicker is disposed');
    const snapshot = validateAndSnapshotScene(scene);
    this.generation += 1;
    this.scene = snapshot;
    this.textureSet?.dispose();
    this.textureSet = undefined;
    this.textureLoad = undefined;
    this.textureFailure = undefined;
    this.bvhPicker.clear();
    return this.generation;
  }

  /** Explicitly invalidate a primitive after mutating its positions or indices. */
  invalidateGeometry(geometryKey: object): void {
    if (this.disposed) return;
    this.bvhPicker.invalidateGeometry(geometryKey);
  }

  async pick(input: CursorRayInput): Promise<ViewerAlphaAwareScenePickResult> {
    if (this.disposed) return unsupported('alpha-aware scene picker is disposed');
    const scene = this.scene;
    if (!scene) return unsupported('no alpha-aware picking scene is loaded');
    const generation = this.generation;

    const budgetFailure = checkSceneBvhBudget(scene.objects, {
      maxVertices: this.maxSceneVertices,
      maxTriangles: this.maxSceneTriangles,
      maxBytes: this.maxSceneBvhBytes,
    });
    if (budgetFailure !== undefined) return unsupported(budgetFailure);

    const bvhInstances: ViewerAlphaBvhPickInstance[] = [];
    for (const object of scene.objects) {
      const built = this.bvhPicker.getBvhResultFor(object);
      if (built.kind === 'fallback') {
        return unsupported('BVH geometry is unavailable: ' + built.reason, object.id);
      }
      bvhInstances.push({
        id: object.id,
        bvh: built.bvh,
        primitive: object.primitive,
        material: object.material,
        worldMatrix: object.worldMatrix,
        doubleSided: object.doubleSided,
        frontFace: object.frontFace,
      });
    }

    const textureResult = await this.getTextureSet(scene, generation);
    if ('state' in textureResult) return textureResult;
    if (generation !== this.generation || this.scene !== scene) {
      return unsupported('scene was replaced while alpha texture decoding was pending');
    }

    try {
      return pickViewerAlphaAwareBvhScene({
        ...input,
        instances: bvhInstances,
        cpuTextures: textureResult.textures,
        ...(this.maxAlphaCandidateTests === undefined
          ? {}
          : { maxAlphaCandidateTests: this.maxAlphaCandidateTests }),
      });
    } catch (error) {
      return unsupported('alpha-aware BVH query failed: ' +
        (error instanceof Error ? error.message : String(error)));
    }
  }

  /** Terminal cleanup; pending decodes are serialized and disposed when they settle. */
  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.generation += 1;
    this.scene = undefined;
    this.textureSet?.dispose();
    this.textureSet = undefined;
    this.textureLoad = undefined;
    this.textureFailure = undefined;
    this.bvhPicker.clear();
  }

  private async getTextureSet(
    scene: ViewerAlphaAwareScenePickerScene,
    generation: number,
  ): Promise<ViewerAlphaPickTextureSet | { readonly state: 'unsupported'; readonly reason: string }> {
    if (this.textureFailure !== undefined) {
      return { state: 'unsupported', reason: this.textureFailure };
    }
    if (this.textureSet !== undefined) return this.textureSet;

    let pending = this.textureLoad;
    if (!pending || pending.generation !== generation) {
      const decodePromise = this.decodeLane.then(async (): Promise<ViewerAlphaPickTextureSet | undefined> => {
        if (this.disposed || generation !== this.generation || this.scene !== scene) return undefined;
        const decoded = await decodeViewerAlphaPickTextures({
          document: scene.document,
          buffers: scene.buffers,
          primitives: uniquePrimitives(scene.objects),
        }, this.textureDecodeOptions);
        if (this.disposed || generation !== this.generation || this.scene !== scene) {
          decoded.dispose();
          return undefined;
        }
        return decoded;
      });
      this.decodeLane = decodePromise.then(() => undefined, () => undefined);
      pending = { generation, promise: decodePromise };
      this.textureLoad = pending;
    }

    let decoded: ViewerAlphaPickTextureSet | undefined;
    try {
      decoded = await pending.promise;
    } catch (error) {
      const reason = 'base-color CPU texture decode failed: ' +
        (error instanceof Error ? error.message : String(error));
      if (generation !== this.generation || this.scene !== scene || this.disposed) {
        return { state: 'unsupported', reason: 'scene changed while alpha texture decoding failed' };
      }
      this.textureLoad = undefined;
      this.textureFailure = reason;
      return { state: 'unsupported', reason };
    }
    if (decoded === undefined || generation !== this.generation || this.scene !== scene || this.disposed) {
      decoded?.dispose();
      return { state: 'unsupported', reason: 'scene changed while alpha texture decoding was pending' };
    }
    if (this.textureSet === undefined) this.textureSet = decoded;
    this.textureLoad = undefined;
    return this.textureSet;
  }
}

const BVH_ESTIMATED_BYTES_PER_NODE = 256;

/** Estimate retained BVH arrays plus a conservative per-node JS object allowance. */
function estimateBvhBytes(vertexCount: number, triangleCount: number): number {
  // buildIndexedMeshBvh stores Float64 positions (24 B/vertex), Uint32 indices
  // and order (16 B/triangle), Float64 centroids (24 B/triangle), and fewer
  // than 2*T nodes for a binary tree. The node allowance is intentionally an
  // estimate because JS object overhead is engine-dependent.
  return vertexCount * 24 + triangleCount * (40 + 2 * BVH_ESTIMATED_BYTES_PER_NODE);
}

function validatedLimit(value: number, name: string): number {
  if (!Number.isSafeInteger(value) || value < 0) {
    throw new RangeError(name + ' must be a non-negative safe integer');
  }
  return value;
}

function checkSceneBvhBudget(
  objects: readonly ViewerAlphaAwareScenePickObject[],
  limits: { readonly maxVertices: number; readonly maxTriangles: number; readonly maxBytes: number },
): string | undefined {
  const seen = new Set<object>();
  let vertices = 0;
  let triangles = 0;
  let estimatedBytes = 0;
  for (const object of objects) {
    if (seen.has(object.geometryKey)) continue;
    seen.add(object.geometryKey);
    const vertexValues = object.positions.length;
    const indexValues = object.indices.length;
    const vertexCount = vertexValues / 3;
    const triangleCount = indexValues / 3;
    if (!Number.isSafeInteger(vertexCount) || vertexValues % 3 !== 0 ||
        !Number.isSafeInteger(triangleCount) || indexValues % 3 !== 0) {
      return 'scene BVH preflight rejected malformed position or triangle streams';
    }
    vertices += vertexCount;
    triangles += triangleCount;
    estimatedBytes += estimateBvhBytes(vertexCount, triangleCount);
    if (!Number.isSafeInteger(vertices) || !Number.isSafeInteger(triangles) ||
        !Number.isSafeInteger(estimatedBytes)) {
      return 'scene BVH preflight totals exceed safe integer limits';
    }
    if (vertices > limits.maxVertices || triangles > limits.maxTriangles ||
        estimatedBytes > limits.maxBytes) {
      return 'scene exceeds aggregate lazy BVH budget ' +
        '(vertices ' + vertices + '/' + limits.maxVertices +
        ', triangles ' + triangles + '/' + limits.maxTriangles +
        ', estimated bytes ' + estimatedBytes + '/' + limits.maxBytes + ')';
    }
  }
  return undefined;
}

function uniquePrimitives(objects: readonly ViewerAlphaAwareScenePickObject[]): readonly StaticPrimitive[] {
  const seen = new Set<StaticPrimitive>();
  const primitives: StaticPrimitive[] = [];
  for (const object of objects) {
    if (seen.has(object.primitive)) continue;
    seen.add(object.primitive);
    primitives.push(object.primitive);
  }
  return primitives;
}

function validateAndSnapshotScene(
  scene: ViewerAlphaAwareScenePickerScene,
): ViewerAlphaAwareScenePickerScene {
  if (scene === null || typeof scene !== 'object' || !Array.isArray(scene.objects) ||
      !Array.isArray(scene.buffers) || scene.document === null || typeof scene.document !== 'object') {
    throw new TypeError('scene requires a document, buffer array, and selected-scene object array');
  }
  const ids = new Set<string>();
  const geometry = new Map<object, { readonly positions: ArrayLike<number>; readonly indices: ArrayLike<number> }>();
  const objects = scene.objects.map((object, index) => {
    if (object === null || typeof object !== 'object' ||
        typeof object.id !== 'string' || object.id.trim().length === 0 ||
        ids.has(object.id)) {
      throw new TypeError('scene object ' + index + ' must have a unique non-empty id');
    }
    ids.add(object.id);
    if (!object.geometryKey || typeof object.geometryKey !== 'object' ||
        !object.primitive || !object.material ||
        object.positions !== object.primitive.positions ||
        object.indices !== object.primitive.indices ||
        object.material.sourceIndex !== (object.primitive.materialIndex ?? null)) {
      throw new TypeError('scene object ' + object.id + ' must pair one primitive, its material and its source geometry');
    }
    if (typeof object.doubleSided !== 'boolean') {
      throw new TypeError('scene object ' + object.id + ' doubleSided must be boolean');
    }
    const previous = geometry.get(object.geometryKey);
    if (previous && (previous.positions !== object.positions || previous.indices !== object.indices)) {
      throw new TypeError('shared geometryKey objects must reference the same position and index arrays');
    }
    geometry.set(object.geometryKey, { positions: object.positions, indices: object.indices });
    return Object.freeze({ ...object });
  });
  return Object.freeze({
    document: scene.document,
    buffers: Object.freeze(scene.buffers.slice()),
    objects: Object.freeze(objects),
  });
}
