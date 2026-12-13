/**
 * Vertex input contract for the viewer's GPU-skinned direct pipeline.
 * Slots 0/1 are deformed position/normal vec4 streams. Slot 2 is the
 * unchanged 64-byte viewer interleaved stream:
 * POSITION@0, NORMAL@12, UV@24, TANGENT@32, COLOR_0@48.
 * Shader locations follow ../materials/viewer-shader.ts: tangent=3, color=4.
 */
export function createViewerSkinnedVertexBufferLayouts(): GPUVertexBufferLayout[] {
  return [
    {
      arrayStride: 16,
      attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x4' }],
    },
    {
      arrayStride: 16,
      attributes: [{ shaderLocation: 1, offset: 0, format: 'float32x4' }],
    },
    {
      arrayStride: 64,
      attributes: [
        { shaderLocation: 2, offset: 24, format: 'float32x2' },
        { shaderLocation: 3, offset: 32, format: 'float32x4' },
        { shaderLocation: 4, offset: 48, format: 'float32x4' },
      ],
    },
  ];
}

export function createViewerSkinnedPrimitiveState(mirrored: boolean): GPUPrimitiveState {
  return {
    topology: 'triangle-list',
    frontFace: mirrored ? 'cw' : 'ccw',
    // Skinning can change winding per triangle; culling by mesh-node determinant
    // alone would silently drop valid reflected/folded deformed triangles.
    cullMode: 'none',
  };
}
