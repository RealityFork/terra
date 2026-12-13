/** Interleaved rigid vertices shared by the viewer, static renderer and LOD packing.
 * CPU offsets are counted in floats. WebGPU attributes are addressed in bytes. */
export const VIEWER_VERTEX_FLOATS = 16;
export const VIEWER_VERTEX_STRIDE_BYTES = VIEWER_VERTEX_FLOATS * Float32Array.BYTES_PER_ELEMENT;
export const VIEWER_VERTEX_OFFSETS = Object.freeze({
  POSITION: 0,
  NORMAL: 3,
  TEXCOORD_0: 6,
  TANGENT: 8,
  COLOR_0: 12,
});

function attribute<S extends keyof typeof VIEWER_VERTEX_OFFSETS, L extends number, F extends GPUVertexFormat>(
  semantic: S, shaderLocation: L, format: F,
) {
  const offset = VIEWER_VERTEX_OFFSETS[semantic] * Float32Array.BYTES_PER_ELEMENT;
  return Object.freeze({ semantic, shaderLocation, offset, format });
}

export const VIEWER_VERTEX_ATTRIBUTES = Object.freeze([
  attribute('POSITION', 0, 'float32x3'),
  attribute('NORMAL', 1, 'float32x3'),
  attribute('TEXCOORD_0', 2, 'float32x2'),
  attribute('TANGENT', 3, 'float32x4'),
  attribute('COLOR_0', 4, 'float32x4'),
]);

export const VIEWER_VERTEX_LAYOUT = Object.freeze({
  arrayStride: VIEWER_VERTEX_STRIDE_BYTES,
  attributes: Object.freeze(VIEWER_VERTEX_ATTRIBUTES.map(({ shaderLocation, offset, format }) =>
    Object.freeze({ shaderLocation, offset, format }))),
}) satisfies GPUVertexBufferLayout;
