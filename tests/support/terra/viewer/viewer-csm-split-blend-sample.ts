import { fitCascadedShadowBlendMaps } from '../../../../src/terra/lighting/shadows/cascaded-shadow-blend-fit.ts';
import { parseGLB } from '../../../../src/terra/gltf/glb.ts';
import type { CascadedShadowVec3, PerspectiveShadowCamera } from '../../../../src/terra/lighting/shadows/cascaded-shadow.ts';

function align4(value: number): number {
  return Math.ceil(value / 4) * 4;
}

function addQuad(
  positions: number[],
  normals: number[],
  indices: number[],
  corners: readonly (readonly [number, number, number])[],
  normal: readonly [number, number, number],
): void {
  const start = positions.length / 3;
  for (const corner of corners) {
    positions.push(...corner);
    normals.push(...normal);
  }
  indices.push(start, start + 1, start + 2, start, start + 2, start + 3);
}

function buildGeometry(): { positions: Float32Array; normals: Float32Array; indices: Uint16Array } {
  const positions: number[] = [];
  const normals: number[] = [];
  const indices: number[] = [];
  addQuad(positions, normals, indices, [
    [-8, 0, 8], [8, 0, 8], [8, 0, -12], [-8, 0, -12],
  ], [0, 1, 0]);

  const x0 = -0.65, x1 = 0.65, y0 = 0, y1 = 1.5, z0 = -0.5, z1 = 0.5;
  addQuad(positions, normals, indices, [[x0,y0,z1],[x1,y0,z1],[x1,y1,z1],[x0,y1,z1]], [0,0,1]);
  addQuad(positions, normals, indices, [[x1,y0,z0],[x0,y0,z0],[x0,y1,z0],[x1,y1,z0]], [0,0,-1]);
  addQuad(positions, normals, indices, [[x1,y0,z1],[x1,y0,z0],[x1,y1,z0],[x1,y1,z1]], [1,0,0]);
  addQuad(positions, normals, indices, [[x0,y0,z0],[x0,y0,z1],[x0,y1,z1],[x0,y1,z0]], [-1,0,0]);
  addQuad(positions, normals, indices, [[x0,y1,z1],[x1,y1,z1],[x1,y1,z0],[x0,y1,z0]], [0,1,0]);
  addQuad(positions, normals, indices, [[x0,y0,z0],[x1,y0,z0],[x1,y0,z1],[x0,y0,z1]], [0,-1,0]);

  return {
    positions: new Float32Array(positions),
    normals: new Float32Array(normals),
    indices: new Uint16Array(indices),
  };
}

function packGlb(document: Record<string, unknown>, binary: Uint8Array): Uint8Array {
  const json = new TextEncoder().encode(JSON.stringify(document));
  const jsonLength = align4(json.byteLength);
  const binLength = align4(binary.byteLength);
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
  output.set(binary, binHeader + 8);
  return output;
}

/**
 * Self-authored, deterministic sample for visually inspecting CSM split blending.
 * It contains one large matte receiver plane and one centered box caster. It
 * makes no promise about shadow quality; use it only with a real viewer capture.
 */
export const TERRA_CSM_SPLIT_BLEND_SAMPLE = Object.freeze({
  source: 'Generated in-code GLB; no external asset or license dependency.',
  camera: Object.freeze({
    position: Object.freeze([0, 4, 1.12] as const),
    forward: Object.freeze([0, -0.75, -Math.sqrt(7) / 4] as const),
    up: Object.freeze([0, 1, 0] as const),
    verticalFovRadians: 50 * Math.PI / 180,
    aspect: 16 / 9,
    nearDistance: 0.1,
    farDistance: 14,
  } satisfies PerspectiveShadowCamera),
  lightRayDirection: Object.freeze([0, -Math.SQRT1_2, -Math.SQRT1_2] as const satisfies CascadedShadowVec3),
  cascadeCount: 3,
  logarithmicBlend: 0,
  mapWidth: 1024,
  mapHeight: 1024,
  lightDepthPadding: 4,
  overlapFraction: 0.4,
  suggestedModes: Object.freeze([
    'Compare overlapFraction 0 and 0.4 with the same camera, light, geometry, map size, and filter.',
    'Keep the camera static and inspect the ground shadow near the first cascade boundary.',
    'Then move the camera slowly through the split; this sample only isolates the receiver-shadow transition.',
  ]),
});

export function buildTerraCsmSplitBlendSampleGlb(): Uint8Array {
  const geometry = buildGeometry();
  const offsets = {
    positions: 0,
    normals: geometry.positions.byteLength,
    indices: geometry.positions.byteLength + geometry.normals.byteLength,
  };
  const rawBinaryLength = offsets.indices + geometry.indices.byteLength;
  const binary = new Uint8Array(align4(rawBinaryLength));
  binary.set(new Uint8Array(geometry.positions.buffer), offsets.positions);
  binary.set(new Uint8Array(geometry.normals.buffer), offsets.normals);
  binary.set(new Uint8Array(geometry.indices.buffer), offsets.indices);

  const positions = Array.from(geometry.positions);
  const min = [Infinity, Infinity, Infinity];
  const max = [-Infinity, -Infinity, -Infinity];
  for (let vertex = 0; vertex < positions.length; vertex += 3) {
    for (let axis = 0; axis < 3; axis += 1) {
      min[axis] = Math.min(min[axis]!, positions[vertex + axis]!);
      max[axis] = Math.max(max[axis]!, positions[vertex + axis]!);
    }
  }

  return packGlb({
    asset: { version: '2.0', generator: 'Terra CSM split-blend visual fixture' },
    scene: 0,
    scenes: [{ name: 'CSM boundary sample', nodes: [0] }],
    nodes: [{ name: 'Receiver plane and central caster', mesh: 0 }],
    meshes: [{
      name: 'Matte ground and centered box',
      primitives: [{ attributes: { POSITION: 0, NORMAL: 1 }, indices: 2, material: 0, mode: 4 }],
    }],
    materials: [{
      name: 'Neutral matte receiver/caster',
      pbrMetallicRoughness: {
        baseColorFactor: [0.62, 0.65, 0.68, 1],
        metallicFactor: 0,
        roughnessFactor: 0.86,
      },
    }],
    buffers: [{ byteLength: rawBinaryLength }],
    bufferViews: [
      { buffer: 0, byteOffset: offsets.positions, byteLength: geometry.positions.byteLength, target: 34962 },
      { buffer: 0, byteOffset: offsets.normals, byteLength: geometry.normals.byteLength, target: 34962 },
      { buffer: 0, byteOffset: offsets.indices, byteLength: geometry.indices.byteLength, target: 34963 },
    ],
    accessors: [
      { bufferView: 0, componentType: 5126, count: geometry.positions.length / 3, type: 'VEC3', min, max },
      { bufferView: 1, componentType: 5126, count: geometry.normals.length / 3, type: 'VEC3' },
      { bufferView: 2, componentType: 5123, count: geometry.indices.length, type: 'SCALAR' },
    ],
  }, binary);
}

/** CPU-only fixture check for a receiver at the expected blocker-shadow location. */
export function evaluateTerraCsmSplitBlendSampleCoverage(): {
  readonly receiverDepth: number;
  readonly splitDepth: number;
  readonly halfBlendWidth: number;
  readonly inBlendBand: boolean;
  readonly bothMapsCoverReceiver: boolean;
} {
  const { camera, lightRayDirection, cascadeCount, logarithmicBlend, mapWidth, mapHeight,
    lightDepthPadding, overlapFraction } = TERRA_CSM_SPLIT_BLEND_SAMPLE;
  const [fx, fy, fz] = camera.forward;
  const forwardLength = Math.hypot(fx, fy, fz);
  const forward: CascadedShadowVec3 = [fx / forwardLength, fy / forwardLength, fz / forwardLength];
  const receiver: CascadedShadowVec3 = [0, 0, -1.5];
  const receiverDepth = (receiver[0] - camera.position[0]) * forward[0] +
    (receiver[1] - camera.position[1]) * forward[1] +
    (receiver[2] - camera.position[2]) * forward[2];
  const fitted = fitCascadedShadowBlendMaps(camera, lightRayDirection, {
    nearDistance: camera.nearDistance,
    farDistance: camera.farDistance,
    cascadeCount,
    logarithmicBlend,
    width: mapWidth,
    height: mapHeight,
    lightDepthPadding,
    overlapFraction,
  });
  const splitDepth = fitted.splits.boundaries[1]!;
  const halfBlendWidth = fitted.halfWidths[0]!;
  const inBlendBand = receiverDepth >= splitDepth - halfBlendWidth &&
    receiverDepth <= splitDepth + halfBlendWidth;
  const bothMapsCoverReceiver = fitted.receiverRanges[0]!.nearDistance <= receiverDepth &&
    fitted.receiverRanges[0]!.farDistance >= receiverDepth &&
    fitted.receiverRanges[1]!.nearDistance <= receiverDepth &&
    fitted.receiverRanges[1]!.farDistance >= receiverDepth;
  return { receiverDepth, splitDepth, halfBlendWidth, inBlendBand, bothMapsCoverReceiver };
}

export function assertTerraCsmSplitBlendSampleSourceIsValid(source: Uint8Array): void {
  const parsed = parseGLB(source);
  if (!parsed.bin) throw new Error('CSM sample GLB must contain embedded geometry');
  const asset = parsed.json.asset as { version?: unknown } | undefined;
  if (asset?.version !== '2.0') throw new Error('CSM sample GLB must declare glTF 2.0');
}
