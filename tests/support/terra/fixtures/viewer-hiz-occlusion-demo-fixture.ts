import { mat4, vec3 } from '../../../../src/math.ts';

export interface ViewerHiZOcclusionDemoCamera {
  readonly eye: readonly [number, number, number];
  readonly target: readonly [number, number, number];
  readonly up: readonly [number, number, number];
  readonly verticalFovRadians: number;
  readonly nearDistance: number;
  readonly farDistance: number;
  readonly viewportWidth: number;
  readonly viewportHeight: number;
  readonly clipFromWorld: Float32Array;
}

export const VIEWER_HIZ_OCCLUSION_DEMO_EXPECTED = Object.freeze({
  clusterCommands: 4,
  visibleCommands: 3,
  occludedCommands: 1,
  occludedNodeNames: Object.freeze(['Occluded target · green']),
  visibleNodeNames: Object.freeze([
    'Occluder · red',
    'Left visible target · blue',
    'Right visible target · blue',
  ]),
});

function normalize(x: number, y: number, z: number): [number, number, number] {
  const length = Math.hypot(x, y, z);
  if (!(length > 0) || !Number.isFinite(length)) throw new RangeError('fixture basis is invalid');
  return [x / length, y / length, z / length];
}

function dot(a: readonly number[], b: readonly number[]): number {
  return a[0]! * b[0]! + a[1]! * b[1]! + a[2]! * b[2]!;
}

function panelPositions(halfWidth: number, halfHeight: number, right: readonly number[], up: readonly number[]): Float32Array {
  const coordinates = [
    [-halfWidth, -halfHeight],
    [halfWidth, -halfHeight],
    [halfWidth, halfHeight],
    [-halfWidth, halfHeight],
  ] as const;
  const result = new Float32Array(12);
  for (let vertex = 0; vertex < 4; vertex += 1) {
    const [x, y] = coordinates[vertex]!;
    for (let axis = 0; axis < 3; axis += 1) {
      result[vertex * 3 + axis] = Math.fround(right[axis]! * x + up[axis]! * y);
    }
  }
  return result;
}

function buildGlb(): Uint8Array {
  const direction = normalize(
    Math.sin(Math.atan2(0.55, 1)) * Math.cos(Math.asin(0.42 / Math.hypot(0.55, 0.42, 1))),
    Math.sin(Math.asin(0.42 / Math.hypot(0.55, 0.42, 1))),
    Math.cos(Math.atan2(0.55, 1)) * Math.cos(Math.asin(0.42 / Math.hypot(0.55, 0.42, 1))),
  );
  const right = normalize(direction[2]!, 0, -direction[0]!);
  const up = normalize(
    direction[1]! * right[2]! - direction[2]! * right[1]!,
    direction[2]! * right[0]! - direction[0]! * right[2]!,
    direction[0]! * right[1]! - direction[1]! * right[0]!,
  );
  const panels = [
    panelPositions(2.7, 2.8, right, up),
    panelPositions(0.7, 0.7, right, up),
    panelPositions(0.55, 0.55, right, up),
  ];
  const indices = new Uint16Array([0, 1, 2, 0, 2, 3]);
  const binaryBytes = panels.reduce((sum, value) => sum + value.byteLength, 0) + 3 * indices.byteLength;
  const binary = new Uint8Array((binaryBytes + 3) & ~3);
  const data = new DataView(binary.buffer);
  const bufferViews: Array<{ buffer: number; byteOffset: number; byteLength: number; target: number }> = [];
  const accessors: Array<Record<string, unknown>> = [];
  const appendPositions = (positions: Float32Array): number => {
    const offset = (bufferViews.length === 0 ? 0 : (bufferViews[bufferViews.length - 1]!.byteOffset +
      bufferViews[bufferViews.length - 1]!.byteLength + 3) & ~3);
    for (let index = 0; index < positions.length; index += 1) {
      data.setFloat32(offset + index * 4, positions[index]!, true);
    }
    const viewIndex = bufferViews.length;
    bufferViews.push({ buffer: 0, byteOffset: offset, byteLength: positions.byteLength, target: 34962 });
    const minimum = [Infinity, Infinity, Infinity];
    const maximum = [-Infinity, -Infinity, -Infinity];
    for (let vertex = 0; vertex < positions.length / 3; vertex += 1) {
      for (let axis = 0; axis < 3; axis += 1) {
        const value = positions[vertex * 3 + axis]!;
        minimum[axis] = Math.min(minimum[axis]!, value);
        maximum[axis] = Math.max(maximum[axis]!, value);
      }
    }
    accessors.push({
      bufferView: viewIndex,
      componentType: 5126,
      count: positions.length / 3,
      type: 'VEC3',
      min: minimum,
      max: maximum,
    });
    return accessors.length - 1;
  };
  const appendIndices = (): number => {
    const previous = bufferViews[bufferViews.length - 1]!;
    const offset = (previous.byteOffset + previous.byteLength + 3) & ~3;
    for (let index = 0; index < indices.length; index += 1) {
      data.setUint16(offset + index * 2, indices[index]!, true);
    }
    const viewIndex = bufferViews.length;
    bufferViews.push({ buffer: 0, byteOffset: offset, byteLength: indices.byteLength, target: 34963 });
    accessors.push({
      bufferView: viewIndex,
      componentType: 5123,
      count: indices.length,
      type: 'SCALAR',
    });
    return accessors.length - 1;
  };

  const positionAccessors = panels.map(appendPositions);
  const indexAccessors = panels.map(appendIndices);
  const sideOffset = 6.5;
  const hiddenOffset = 2;
  const nodeTranslations = [
    [0, 0, 0],
    [-direction[0]! * hiddenOffset, -direction[1]! * hiddenOffset, -direction[2]! * hiddenOffset],
    [-direction[0]! * 2 - right[0]! * sideOffset,
      -direction[1]! * 2 - right[1]! * sideOffset,
      -direction[2]! * 2 - right[2]! * sideOffset],
    [-direction[0]! * 2 + right[0]! * sideOffset,
      -direction[1]! * 2 + right[1]! * sideOffset,
      -direction[2]! * 2 + right[2]! * sideOffset],
  ];
  const json = new TextEncoder().encode(JSON.stringify({
    asset: { version: '2.0', generator: 'Terra self-authored Hi-Z occlusion sample' },
    scene: 0,
    scenes: [{ nodes: [0, 1, 2, 3] }],
    nodes: [
      { mesh: 0, name: 'Occluder · red', translation: nodeTranslations[0] },
      { mesh: 1, name: 'Occluded target · green', translation: nodeTranslations[1] },
      { mesh: 2, name: 'Left visible target · blue', translation: nodeTranslations[2] },
      { mesh: 2, name: 'Right visible target · blue', translation: nodeTranslations[3] },
    ],
    meshes: [
      { name: 'Large opaque occluder', primitives: [{ attributes: { POSITION: positionAccessors[0] }, indices: indexAccessors[0], material: 0, mode: 4 }] },
      { name: 'Centered hidden panel', primitives: [{ attributes: { POSITION: positionAccessors[1] }, indices: indexAccessors[1], material: 1, mode: 4 }] },
      { name: 'Shared side panel', primitives: [{ attributes: { POSITION: positionAccessors[2] }, indices: indexAccessors[2], material: 2, mode: 4 }] },
    ],
    materials: [
      { name: 'Occluder red', alphaMode: 'OPAQUE', doubleSided: true, pbrMetallicRoughness: { baseColorFactor: [0.9, 0.13, 0.07, 1], metallicFactor: 0, roughnessFactor: 1 } },
      { name: 'Hidden green', alphaMode: 'OPAQUE', pbrMetallicRoughness: { baseColorFactor: [0.08, 0.85, 0.15, 1], metallicFactor: 0, roughnessFactor: 1 } },
      { name: 'Visible blue', alphaMode: 'OPAQUE', pbrMetallicRoughness: { baseColorFactor: [0.08, 0.3, 0.95, 1], metallicFactor: 0, roughnessFactor: 1 } },
    ],
    buffers: [{ byteLength: binary.byteLength }],
    bufferViews,
    accessors,
  }));
  const jsonLength = (json.byteLength + 3) & ~3;
  const totalLength = 12 + 8 + jsonLength + 8 + binary.byteLength;
  const glb = new Uint8Array(totalLength);
  const view = new DataView(glb.buffer);
  view.setUint32(0, 0x46546c67, true);
  view.setUint32(4, 2, true);
  view.setUint32(8, totalLength, true);
  view.setUint32(12, jsonLength, true);
  view.setUint32(16, 0x4e4f534a, true);
  glb.fill(0x20, 20, 20 + jsonLength);
  glb.set(json, 20);
  const binHeader = 20 + jsonLength;
  view.setUint32(binHeader, binary.byteLength, true);
  view.setUint32(binHeader + 4, 0x004e4942, true);
  glb.set(binary, binHeader + 8);
  return glb;
}

/** Self-authored GLB: one broad front panel, one fully covered target, two side targets sharing a mesh. */
export function createViewerHiZOcclusionDemoGlb(): Uint8Array {
  return buildGlb();
}

/** Fixed QA camera intentionally matches the viewer's default orbit direction, with a stable distance/FOV. */
export function createViewerHiZOcclusionDemoCamera(
  viewportWidth = 1280,
  viewportHeight = 720,
): ViewerHiZOcclusionDemoCamera {
  if (!Number.isSafeInteger(viewportWidth) || viewportWidth <= 0 ||
      !Number.isSafeInteger(viewportHeight) || viewportHeight <= 0) {
    throw new RangeError('fixture viewport dimensions must be positive safe integers');
  }
  const azimuth = Math.atan2(0.55, 1);
  const elevation = Math.asin(0.42 / Math.hypot(0.55, 0.42, 1));
  const direction = normalize(
    Math.sin(azimuth) * Math.cos(elevation),
    Math.sin(elevation),
    Math.cos(azimuth) * Math.cos(elevation),
  );
  const eye = [direction[0] * 10, direction[1] * 10, direction[2] * 10] as const;
  const target = [0, 0, 0] as const;
  const up = [0, 1, 0] as const;
  const nearDistance = 0.1;
  const farDistance = 40;
  const verticalFovRadians = 50 * Math.PI / 180;
  const view = mat4.lookAt(mat4.create(), vec3.fromValues(...eye), vec3.fromValues(...target), [...up]);
  const projection = mat4.perspectiveZO(
    mat4.create(),
    verticalFovRadians,
    viewportWidth / viewportHeight,
    nearDistance,
    farDistance,
  );
  const clipFromWorld = mat4.multiply(mat4.create(), projection, view);
  return Object.freeze({
    eye,
    target,
    up,
    verticalFovRadians,
    nearDistance,
    farDistance,
    viewportWidth,
    viewportHeight,
    clipFromWorld,
  });
}
