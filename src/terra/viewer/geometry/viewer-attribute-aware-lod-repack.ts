import type { PreparedAttributeAwareLodLevel, PreparedAttributeAwareLodSet } from '../../geometry/attribute-aware-lod-preparation.ts';
import { packViewerVertices } from '../viewer-geometry.ts';

export {
  VIEWER_VERTEX_FLOATS as VIEWER_LOD_VERTEX_FLOATS,
  VIEWER_VERTEX_STRIDE_BYTES as VIEWER_LOD_VERTEX_STRIDE_BYTES,
  VIEWER_VERTEX_OFFSETS as VIEWER_LOD_VERTEX_OFFSETS,
  VIEWER_VERTEX_ATTRIBUTES as VIEWER_LOD_VERTEX_ATTRIBUTE_LAYOUT,
} from './viewer-vertex-layout.ts';

export class ViewerAttributeAwareLodRepackError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'ViewerAttributeAwareLodRepackError';
  }
}

export interface RepackedViewerLodLevel {
  readonly kind: PreparedAttributeAwareLodLevel['kind'];
  /** Position in the source prepared set; survives worker structured clone as scalar provenance. */
  readonly sourceLevelIndex: number;
  /** Receiver-side CPU level identity when repacked from an authentic prepared set. */
  readonly geometryIdentity?: object;
  /** Viewer private 16-float vertex layout: POSITION, NORMAL, UV, TANGENT, RGBA. */
  readonly vertices: Float32Array;
  readonly indices: Uint32Array;
  /** Optional paired location-5 UV stream from the same validated level. */
  readonly texcoord1Stream?: Float32Array;
  readonly vertexCount: number;
  readonly indexCount: number;
  readonly triangleCount: number;
  readonly objectSpaceErrorBound: number;
}

function validateFloatAttribute(
  value: unknown,
  vertexCount: number,
  components: readonly number[],
  semantic: string,
  required: boolean,
): Float32Array | undefined {
  if (value === undefined) {
    if (required) throw new ViewerAttributeAwareLodRepackError(semantic + ' is required by the GLB viewer vertex layout');
    return undefined;
  }
  if (!(value instanceof Float32Array) || !components.some((count) => value.length === vertexCount * count)) {
    throw new ViewerAttributeAwareLodRepackError(semantic + ' must be a Float32Array with the expected vertex component count');
  }
  const color = semantic === 'COLOR_0';
  const rgba = color && value.length === vertexCount * 4;
  for (let i = 0; i < value.length; i++) {
    const component = value[i]!;
    if (!Number.isFinite(component)) {
      throw new ViewerAttributeAwareLodRepackError(semantic + ' contains non-finite values');
    }
    if (color && (component < 0 || component > 1)) {
      const field = rgba && i % 4 === 3 ? 'COLOR_0 alpha' : 'COLOR_0';
      throw new ViewerAttributeAwareLodRepackError(field + ' components must be in [0, 1]');
    }
  }
  return value;
}

/** Repack one prepared level into the exact interleaved layout consumed by the GLB viewer. */
export function repackAttributeAwareLodLevelForViewer(
  level: PreparedAttributeAwareLodLevel,
  sourceLevelIndex = 0,
): RepackedViewerLodLevel {
  if (!Number.isSafeInteger(sourceLevelIndex) || sourceLevelIndex < 0 ||
      level === null || typeof level !== 'object' ||
      !(level.positions instanceof Float32Array) || level.positions.length === 0 || level.positions.length % 3 !== 0 ||
      !(level.indices instanceof Uint32Array) || level.indices.length === 0 || level.indices.length % 3 !== 0 ||
      !Number.isFinite(level.objectSpaceErrorBound) || level.objectSpaceErrorBound < 0) {
    throw new ViewerAttributeAwareLodRepackError('LOD level has malformed geometry or error metadata');
  }
  const vertexCount = level.positions.length / 3;
  for (let i = 0; i < level.positions.length; i++) {
    if (!Number.isFinite(level.positions[i])) throw new ViewerAttributeAwareLodRepackError('POSITION contains non-finite values');
  }
  const attributes = level.attributes as unknown as Record<string, unknown>;
  if (attributes === null || typeof attributes !== 'object' || Array.isArray(attributes)) {
    throw new ViewerAttributeAwareLodRepackError('LOD attributes must be an object');
  }
  const allowed = new Set(['NORMAL', 'TEXCOORD_0', 'TANGENT', 'COLOR_0']);
  if (Object.keys(attributes).some((name) => !allowed.has(name))) {
    throw new ViewerAttributeAwareLodRepackError('LOD contains an attribute the GLB viewer cannot pack');
  }
  const normals = validateFloatAttribute(attributes.NORMAL, vertexCount, [3], 'NORMAL', true)!;
  const uvs = validateFloatAttribute(attributes.TEXCOORD_0, vertexCount, [2], 'TEXCOORD_0', false);
  const tangents = validateFloatAttribute(attributes.TANGENT, vertexCount, [4], 'TANGENT', false);
  const colors = validateFloatAttribute(attributes.COLOR_0, vertexCount, [3, 4], 'COLOR_0', false);
  if (tangents) {
    for (let vertex = 0; vertex < vertexCount; vertex += 1) {
      const handedness = tangents[vertex * 4 + 3]!;
      if (handedness !== 1 && handedness !== -1) {
        throw new ViewerAttributeAwareLodRepackError('TANGENT handedness must be exactly +1 or -1');
      }
    }
  }

  if (!Number.isSafeInteger(level.triangleCount) || level.triangleCount !== level.indices.length / 3) {
    throw new ViewerAttributeAwareLodRepackError('triangleCount does not match the index array');
  }
  for (let i = 0; i < level.indices.length; i++) {
    if (level.indices[i]! >= vertexCount) throw new ViewerAttributeAwareLodRepackError('index references a missing vertex');
  }

  const vertices = packViewerVertices({
    positions: level.positions, uvs, tangents,
    colors: colors && { values: colors, componentsPerElement: colors.length / vertexCount },
  }, normals);

  return Object.freeze({
    kind: level.kind,
    sourceLevelIndex,
    vertices,
    indices: new Uint32Array(level.indices),
    vertexCount,
    indexCount: level.indices.length,
    triangleCount: level.triangleCount,
    objectSpaceErrorBound: level.objectSpaceErrorBound,
  });
}

/** Repack all prepared levels once, preserving their indices and error metadata. */
export function repackAttributeAwareLodSetForViewer(
  set: PreparedAttributeAwareLodSet,
): readonly RepackedViewerLodLevel[] {
  if (set === null || typeof set !== 'object' || !Array.isArray(set.levels) || set.levels.length === 0) {
    throw new ViewerAttributeAwareLodRepackError('prepared LOD set must contain at least one level');
  }
  return Object.freeze(set.levels.map((level, sourceLevelIndex) => Object.freeze({
    ...repackAttributeAwareLodLevelForViewer(level, sourceLevelIndex),
    geometryIdentity: level,
  })));
}
