import type { StaticPrimitive } from '../gltf/gltf-static-mesh.ts';
import type { GltfSkinnedMeshInstance } from '../gltf/animation/gltf-skinned-scene.ts';
import type { Node } from '../scene/scene-graph.ts';
import { makeViewerBuffer } from './viewer-buffer.ts';
import { createInterleavedGeometry } from './viewer-geometry.ts';
import { modelUniforms, type InstanceTransform } from './viewer-scene-geometry.ts';
import { createViewerSkinPose, type ViewerSkinPose } from './animation/viewer-skinning-pose.ts';
import type { ViewerTexcoord1Geometry, ViewerTexcoord1VertexStream } from './materials/viewer-texcoord1-geometry.ts';

export interface ViewerSceneGeometryResource {
  vertexBuffer: GPUBuffer;
  indexBuffer: GPUBuffer;
  uv1VertexBuffer?: GPUBuffer;
  indexCount: number;
}

export interface ViewerSceneInstanceResource {
  node: Node;
  nodeIndex: number;
  modelBuffer: GPUBuffer;
  modelBindGroup: GPUBindGroup;
  mirrored: boolean;
  visible: boolean;
  skinPose?: ViewerSkinPose;
}

export interface ViewerSceneGpuStageOptions {
  readonly device: GPUDevice;
  readonly modelLayout: GPUBindGroupLayout;
  readonly isCurrentRequest: () => boolean;
}

/** Owns scene buffers until commit transfers them to the viewer's draw resources. */
export function createViewerSceneGpuStage(options: ViewerSceneGpuStageOptions) {
  const buffers = new Set<GPUBuffer>();
  let state: 'staging' | 'committed' | 'rolled-back' = 'staging';
  const assertStaging = (): void => {
    if (state !== 'staging') throw new Error('Viewer scene GPU stage is no longer active.');
    if (!options.isCurrentRequest()) throw new Error('Viewer scene GPU stage was cancelled by a newer request.');
  };
  const trackBuffer = (buffer: GPUBuffer): GPUBuffer => {
    if (state !== 'staging') throw new Error('Viewer scene GPU stage is no longer active.');
    buffers.add(buffer);
    assertStaging();
    return buffer;
  };
  const makeBuffer = (data: Float32Array | Uint32Array, usage: GPUBufferUsageFlags, label: string): GPUBuffer => {
    assertStaging();
    return trackBuffer(makeViewerBuffer(options.device, data, usage, label));
  };

  return {
    get state() { return state; },
    trackBuffer,
    prepareGeometry(
      primitives: Iterable<StaticPrimitive>,
      generatedTangents: ReadonlyMap<StaticPrimitive, Float32Array>,
      pbrUv1Streams?: ReadonlyMap<StaticPrimitive, ViewerTexcoord1Geometry>,
      normalOcclusionUv1Streams?: ReadonlyMap<StaticPrimitive, ViewerTexcoord1VertexStream>,
    ): Map<StaticPrimitive, ViewerSceneGeometryResource> {
      assertStaging();
      const resources = new Map<StaticPrimitive, ViewerSceneGeometryResource>();
      for (const primitive of primitives) {
        const geometry = pbrUv1Streams?.get(primitive)?.geometry ??
          createInterleavedGeometry(primitive, generatedTangents.get(primitive));
        const vertexBuffer = makeBuffer(geometry.vertices, GPUBufferUsage.VERTEX, `GLB mesh ${primitive.meshIndex} vertex data`);
        const indexBuffer = makeBuffer(geometry.indices, GPUBufferUsage.INDEX, `GLB mesh ${primitive.meshIndex} indices`);
        const uv1Data = pbrUv1Streams?.get(primitive)?.texcoord1 ?? normalOcclusionUv1Streams?.get(primitive)?.texcoord1;
        const uv1VertexBuffer = uv1Data
          ? makeBuffer(uv1Data, GPUBufferUsage.VERTEX, `GLB mesh ${primitive.meshIndex} TEXCOORD_1`)
          : undefined;
        resources.set(primitive, {
          vertexBuffer, indexBuffer, ...(uv1VertexBuffer ? { uv1VertexBuffer } : {}), indexCount: geometry.indices.length,
        });
      }
      return resources;
    },
    prepareInstance(transform: InstanceTransform, skinnedInstance?: GltfSkinnedMeshInstance): ViewerSceneInstanceResource {
      const modelBuffer = makeBuffer(modelUniforms(transform), GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
        `GLB node ${transform.nodeIndex} model uniforms`);
      const modelBindGroup = options.device.createBindGroup({
        layout: options.modelLayout, entries: [{ binding: 0, resource: { buffer: modelBuffer } }],
      });
      assertStaging();
      const skinPose = skinnedInstance
        ? createViewerSkinPose(skinnedInstance.skin, skinnedInstance.node, {
          maxMatrixBytes: options.device.limits.maxStorageBufferBindingSize,
        })
        : undefined;
      return {
        node: transform.node, nodeIndex: transform.nodeIndex, modelBuffer, modelBindGroup,
        mirrored: transform.determinant < 0, visible: !transform.singular, ...(skinPose ? { skinPose } : {}),
      };
    },
    transferOwnership(): void {
      if (state !== 'staging') throw new Error('Viewer scene GPU stage is no longer active.');
      state = 'committed';
      buffers.clear();
    },
    rollback(): void {
      if (state !== 'staging') return;
      state = 'rolled-back';
      for (const buffer of buffers) {
        try { buffer.destroy(); } catch { /* continue releasing independent buffers */ }
      }
      buffers.clear();
    },
  };
}
