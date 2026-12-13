import type { PerspectiveShadowCamera } from '../../../../src/terra/lighting/shadows/cascaded-shadow.ts';

export interface ViewerCsmOffCameraSampleCameraPreset {
  readonly camera: PerspectiveShadowCamera;
  /** Orbit target chosen by the authored camera pose. */
  readonly focusPoint: readonly [number, number, number];
  readonly visibleReceiverPoint: readonly [number, number, number];
  readonly expectedShadowPoint: readonly [number, number, number];
}

/**
 * Fixed CPU-test/viewer preset for the generated off-camera caster GLB.
 * A future viewer button should set this view after loading the sample.
 */
export const VIEWER_CSM_OFF_CAMERA_SAMPLE_PRESET: ViewerCsmOffCameraSampleCameraPreset = Object.freeze({
  camera: Object.freeze({
    position: [0, 6, 12] as const,
    forward: [0, -6 / Math.hypot(6, 17), -17 / Math.hypot(6, 17)] as const,
    up: [0, 1, 0] as const,
    verticalFovRadians: 50 * Math.PI / 180,
    aspect: 16 / 9,
    nearDistance: 0.1,
    farDistance: 40,
  }),
  focusPoint: [0, 0, -5] as const,
  visibleReceiverPoint: [0, 0, -10] as const,
  expectedShadowPoint: [0, 0, -10] as const,
});

/** Direction traveled by sunlight rays; the generated caster lies up/right of the receiver. */
export const VIEWER_CSM_OFF_CAMERA_SAMPLE_LIGHT_RAY: readonly [number, number, number] =
  Object.freeze([-1 / Math.sqrt(3), -1 / Math.sqrt(3), -1 / Math.sqrt(3)]);

/**
 * Build a self-contained static GLB with an OPAQUE ground receiver and an
 * OPAQUE cuboid at [10,10,0]. Under VIEWER_CSM_OFF_CAMERA_SAMPLE_LIGHT_RAY,
 * a ray from [0,0,-10] toward the light intersects the cuboid; the cuboid is
 * outside VIEWER_CSM_OFF_CAMERA_SAMPLE_PRESET's camera frustum.
 *
 * The sample contains no textures, animation, skinning, morphs, or extensions.
 */
export function createViewerCsmOffCameraCasterSampleGlb(): Uint8Array {
  const binaryParts: Uint8Array[] = [];
  const bufferViews: Array<Record<string, number>> = [];
  const accessors: Array<Record<string, unknown>> = [];
  let byteOffset = 0;

  const addView = (bytes: Uint8Array, target: number): number => {
    const pad = (4 - (byteOffset & 3)) & 3;
    if (pad > 0) {
      binaryParts.push(new Uint8Array(pad));
      byteOffset += pad;
    }
    const index = bufferViews.length;
    bufferViews.push({ buffer: 0, byteOffset, byteLength: bytes.length, target });
    binaryParts.push(bytes);
    byteOffset += bytes.length;
    return index;
  };
  const addFloatAccessor = (values: readonly number[], count: number): number => {
    const bytes = new Uint8Array(values.length * 4);
    const view = new DataView(bytes.buffer);
    for (let index = 0; index < values.length; index += 1) view.setFloat32(index * 4, values[index]!, true);
    const viewIndex = addView(bytes, 34962);
    const triples = Array.from({ length: count }, (_, index) => [
      values[index * 3]!, values[index * 3 + 1]!, values[index * 3 + 2]!,
    ]);
    const accessorIndex = accessors.length;
    accessors.push({
      bufferView: viewIndex,
      componentType: 5126,
      count,
      type: 'VEC3',
      min: [0, 1, 2].map(axis => Math.min(...triples.map(value => value[axis]!))),
      max: [0, 1, 2].map(axis => Math.max(...triples.map(value => value[axis]!))),
    });
    return accessorIndex;
  };
  const addIndexAccessor = (values: readonly number[]): number => {
    const bytes = new Uint8Array(values.length * 2);
    const view = new DataView(bytes.buffer);
    values.forEach((value, index) => view.setUint16(index * 2, value, true));
    const viewIndex = addView(bytes, 34963);
    const accessorIndex = accessors.length;
    accessors.push({
      bufferView: viewIndex,
      componentType: 5123,
      count: values.length,
      type: 'SCALAR',
      min: [Math.min(...values)],
      max: [Math.max(...values)],
    });
    return accessorIndex;
  };

  const receiverPositions = [
    -12, 0, -12,  12, 0, -12,  12, 0, 12,  -12, 0, 12,
  ];
  const receiverNormals = Array.from({ length: 4 }, () => [0, 1, 0]).flat();
  const receiverIndices = [0, 2, 1, 0, 3, 2];

  const cubeCorners = [
    [-0.5, -0.5, -0.5], [0.5, -0.5, -0.5],
    [0.5, 0.5, -0.5], [-0.5, 0.5, -0.5],
    [-0.5, -0.5, 0.5], [0.5, -0.5, 0.5],
    [0.5, 0.5, 0.5], [-0.5, 0.5, 0.5],
  ] as const;
  const cubePositions = cubeCorners.flat();
  const cubeNormals = cubeCorners.flatMap(([x, y, z]) => {
    const length = Math.hypot(x, y, z);
    return [x / length, y / length, z / length];
  });
  const cubeIndices = [
    0, 2, 1, 0, 3, 2, // -Z
    4, 5, 6, 4, 6, 7, // +Z
    0, 1, 5, 0, 5, 4, // -Y
    3, 7, 6, 3, 6, 2, // +Y
    0, 4, 7, 0, 7, 3, // -X
    1, 2, 6, 1, 6, 5, // +X
  ];

  const receiverPositionAccessor = addFloatAccessor(receiverPositions, 4);
  const receiverNormalAccessor = addFloatAccessor(receiverNormals, 4);
  const receiverIndexAccessor = addIndexAccessor(receiverIndices);
  const casterPositionAccessor = addFloatAccessor(cubePositions, 8);
  const casterNormalAccessor = addFloatAccessor(cubeNormals, 8);
  const casterIndexAccessor = addIndexAccessor(cubeIndices);
  const binary = new Uint8Array(byteOffset);
  let cursor = 0;
  for (const part of binaryParts) {
    binary.set(part, cursor);
    cursor += part.length;
  }

  const document = {
    asset: { version: '2.0', generator: 'Terra generated off-camera CSM sample' },
    buffers: [{ byteLength: binary.length }],
    bufferViews,
    accessors,
    materials: [
      { name: 'Ground receiver', pbrMetallicRoughness: { baseColorFactor: [0.72, 0.76, 0.82, 1], metallicFactor: 0, roughnessFactor: 0.9 } },
      { name: 'Off-camera OPAQUE caster', pbrMetallicRoughness: { baseColorFactor: [0.92, 0.3, 0.12, 1], metallicFactor: 0, roughnessFactor: 0.7 } },
    ],
    meshes: [
      { name: 'Visible receiver plane', primitives: [{ attributes: { POSITION: receiverPositionAccessor, NORMAL: receiverNormalAccessor }, indices: receiverIndexAccessor, material: 0 }] },
      { name: 'Off-camera cuboid', primitives: [{ attributes: { POSITION: casterPositionAccessor, NORMAL: casterNormalAccessor }, indices: casterIndexAccessor, material: 1 }] },
    ],
    nodes: [
      { name: 'receiver plane', mesh: 0 },
      { name: 'off-camera caster', mesh: 1, translation: [10, 10, 0] },
    ],
    scenes: [{ nodes: [0, 1] }],
    scene: 0,
  };
  const jsonBytes = new TextEncoder().encode(JSON.stringify(document));
  const jsonLength = (jsonBytes.length + 3) & ~3;
  const binaryLength = (binary.length + 3) & ~3;
  const totalLength = 12 + 8 + jsonLength + 8 + binaryLength;
  const glb = new Uint8Array(totalLength);
  const header = new DataView(glb.buffer);
  header.setUint32(0, 0x46546c67, true);
  header.setUint32(4, 2, true);
  header.setUint32(8, totalLength, true);
  header.setUint32(12, jsonLength, true);
  header.setUint32(16, 0x4e4f534a, true);
  glb.fill(0x20, 20, 20 + jsonLength);
  glb.set(jsonBytes, 20);
  const binaryHeader = 20 + jsonLength;
  header.setUint32(binaryHeader, binaryLength, true);
  header.setUint32(binaryHeader + 4, 0x004e4942, true);
  glb.set(binary, binaryHeader + 8);
  return glb;
}
