import { composeTerraPbrMultiLightShader } from '../../gi/patch/patch-gi-pbr-bridge.ts';
import { createViewerSkinnedPntNormalMapVertexBufferLayouts } from '../../viewer/animation/viewer-skinning-pnt-normal-map-plan.ts';
import { createViewerSkinnedPrimitiveState } from '../../viewer/animation/viewer-skinning-vertex-layout.ts';
import { DEPTH_FORMAT, rendererShader, readCompilationError, popErrorScopes, type ErrorScopeStack } from './static-renderer-extension-pipelines.ts';
import { TerraStaticGlbRendererError } from './static-renderer-error.ts';

/** PNT deformed vertices use the renderer's chosen color output and existing material/model ABI. */
export async function createTerraStaticMorphSkinPipeline(
  device: GPUDevice,
  format: GPUTextureFormat,
  bindings: { scene: GPUBindGroupLayout; material: GPUBindGroupLayout; model: GPUBindGroupLayout; light?: GPUBindGroupLayout },
  hdrLinear = false,
): Promise<GPURenderPipeline> {
  if (hdrLinear && format !== 'rgba16float') throw new TerraStaticGlbRendererError('HDR morph+skin requires rgba16float');
  const scopes: ErrorScopeStack = { count: 0 };
  try {
    device.pushErrorScope('out-of-memory'); scopes.count++;
    device.pushErrorScope('validation'); scopes.count++;
    const base = rendererShader(undefined, hdrLinear ? 'hdr-linear' : 'sdr');
    const source = bindings.light ? composeTerraPbrMultiLightShader(base, 0) : base;
    const shader = device.createShaderModule({ label: 'Terra morph+skin direct PNT shader', code: source });
    const layout = device.createPipelineLayout({ bindGroupLayouts: [
      bindings.scene, bindings.material, bindings.model, ...(bindings.light ? [bindings.light] : []),
    ] });
    const pipeline = device.createRenderPipeline({
      label: bindings.light ? 'Terra morph+skin PNT bounded direct' : 'Terra morph+skin PNT direct',
      layout,
      vertex: { module: shader, entryPoint: 'vertexMain', buffers: createViewerSkinnedPntNormalMapVertexBufferLayouts() },
      fragment: { module: shader, entryPoint: 'fragmentMain', targets: [{ format }] },
      primitive: createViewerSkinnedPrimitiveState(false),
      depthStencil: { format: DEPTH_FORMAT, depthWriteEnabled: true, depthCompare: 'less' },
    });
    const [compilation, errors] = await Promise.all([readCompilationError(shader), popErrorScopes(device, scopes)]);
    const error = errors.find(Boolean);
    if (compilation || error) throw new TerraStaticGlbRendererError('Morph+skin PNT pipeline validation failed: ' + (compilation ?? error?.message));
    return pipeline;
  } catch (error) {
    await popErrorScopes(device, scopes);
    throw error;
  }
}
