import { createTerraPatchGiPbrMultiLightLinearShader, createTerraPatchGiPbrMultiLightSdrShader } from '../../gi/patch/patch-gi-pbr-bridge.ts';
import { composeStaticRendererInstancedLodShader } from './static-renderer-instanced-lod-pipeline.ts';
import { VIEWER_VERTEX_LAYOUT } from '../../viewer/geometry/viewer-vertex-layout.ts';
import { DEPTH_FORMAT, readCompilationError } from './static-renderer-extension-pipelines.ts';
import { TerraStaticGlbRendererError } from './static-renderer-error.ts';

/** GI face IDs are local to one group/level; bases are indexed by the original instance. */
export function composeStaticRendererCompactLodGiShader(hdr: boolean, base?: string): string {
  let source = composeStaticRendererInstancedLodShader(false,
    base ?? (hdr ? createTerraPatchGiPbrMultiLightLinearShader() : createTerraPatchGiPbrMultiLightSdrShader()));
  const binding = '@group(2) @binding(1) var<storage, read> instanceMap: array<u32>;';
  const model = '  let model = instanceModels[modelIndex];';
  const patch = '  output.patchIndex = input.patchIndex;';
  const fragment = '  if (material.alpha.x < 0.5 && input.patchIndex != 0xffffffffu) {';
  for (const marker of [binding, model, patch, fragment]) {
    if (source.split(marker).length !== 2) throw new TerraStaticGlbRendererError('Compact GI shader source markers changed');
  }
  source = source.replace(binding, binding + '\n@group(2) @binding(2) var<storage, read> instanceGiBases: array<u32>;');
  source = source.replace(model, model +
    '\n  if (modelIndex >= arrayLength(&instanceGiBases)) { output.clipPosition = vec4<f32>(2.0, 2.0, 2.0, 1.0); return output; }' +
    '\n  let giBase = instanceGiBases[modelIndex];');
  source = source.replace(patch,
    '  if (giBase >= 128u || input.patchIndex >= 128u - giBase) { output.clipPosition = vec4<f32>(2.0, 2.0, 2.0, 1.0); return output; }\n' +
    '  output.patchIndex = giBase + input.patchIndex;');
  source = source.replace(fragment,
    '  if (material.alpha.x < 0.5 && input.patchIndex != 0xffffffffu && input.patchIndex < arrayLength(&terraPatchGiSurface)) {');
  return source;
}

export interface TerraCompactLodGiPipelines {
  readonly modelLayout: GPUBindGroupLayout;
  readonly normal: GPURenderPipeline;
  readonly mirrored: GPURenderPipeline;
}

/** Layouts are borrowed; this factory owns no destructible resources. */
export async function createTerraCompactLodGiPipelines(
  device: GPUDevice, format: GPUTextureFormat, scene: GPUBindGroupLayout,
  material: GPUBindGroupLayout, gi: GPUBindGroupLayout, hdr: boolean,
  receiver?: { readonly shader: string; readonly modelLayout: GPUBindGroupLayout },
): Promise<TerraCompactLodGiPipelines> {
  if (hdr && format !== 'rgba16float') throw new TerraStaticGlbRendererError('HDR compact GI requires rgba16float target');
  if (device.limits.maxBindGroups < 4 || device.limits.maxStorageBuffersPerShaderStage < 3) {
    throw new TerraStaticGlbRendererError('Compact GI requires four bind groups and three vertex storage buffers');
  }
  let scopes = 0;
  try {
    device.pushErrorScope('out-of-memory'); scopes++;
    device.pushErrorScope('validation'); scopes++;
    const shader = device.createShaderModule({ label: 'Terra compact LOD GI shader', code: composeStaticRendererCompactLodGiShader(hdr, receiver?.shader) });
    const modelLayout = receiver?.modelLayout ?? device.createBindGroupLayout({ label: 'Terra compact LOD GI models, map and sample bases', entries: [
      { binding: 0, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage', minBindingSize: 144 } },
      { binding: 1, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage', minBindingSize: 4 } },
      { binding: 2, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage', minBindingSize: 4 } },
    ] });
    const layout = device.createPipelineLayout({ bindGroupLayouts: [scene, material, modelLayout, gi] });
    const descriptor: GPURenderPipelineDescriptor = {
      label: 'Terra compact LOD GI OPAQUE pipeline', layout,
      vertex: { module: shader, entryPoint: 'vertexMain', buffers: [
        VIEWER_VERTEX_LAYOUT,
        { arrayStride: 4, stepMode: 'vertex', attributes: [{ shaderLocation: 5, offset: 0, format: 'uint32' }] },
      ] },
      fragment: { module: shader, entryPoint: 'fragmentMain', targets: [{ format }] },
      primitive: { topology: 'triangle-list', frontFace: 'ccw', cullMode: 'back' },
      depthStencil: { format: DEPTH_FORMAT, depthWriteEnabled: true, depthCompare: 'less' },
    };
    const normal = device.createRenderPipeline(descriptor);
    const mirrored = device.createRenderPipeline({ ...descriptor, primitive: { topology: 'triangle-list', frontFace: 'cw', cullMode: 'back' } });
    const errors: (GPUError | null)[] = [];
    while (scopes > 0) { scopes--; errors.push(await device.popErrorScope()); }
    const error = errors.find(value => value !== null);
    if (error) throw new TerraStaticGlbRendererError('Compact GI pipeline setup failed: ' + error.message);
    const compilation = await readCompilationError(shader);
    if (compilation) throw new TerraStaticGlbRendererError('Compact GI shader compilation failed: ' + compilation);
    return { modelLayout, normal, mirrored };
  } catch (error) {
    while (scopes > 0) { scopes--; await device.popErrorScope().catch(() => undefined); }
    throw error;
  }
}
