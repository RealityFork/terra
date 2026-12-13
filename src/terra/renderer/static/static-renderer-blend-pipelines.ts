import { composeTerraPbrMultiLightShader } from '../../gi/patch/patch-gi-pbr-bridge.ts';
import { VIEWER_VERTEX_LAYOUT } from '../../viewer/geometry/viewer-vertex-layout.ts';
import { DEPTH_FORMAT, rendererShader, readCompilationError, popErrorScopes, type ErrorScopeStack } from './static-renderer-extension-pipelines.ts';
import { TerraStaticGlbRendererError } from './static-renderer-error.ts';

export interface StaticBlendPipelineSet {
  readonly opaque: readonly GPURenderPipeline[];
  readonly blend: readonly GPURenderPipeline[];
}

export async function createStaticBlendPipelines(
  device: GPUDevice, format: GPUTextureFormat,
  layouts: readonly GPUBindGroupLayout[], bounded: boolean, hdrLinear = false,
): Promise<StaticBlendPipelineSet> {
  if (hdrLinear && format !== 'rgba16float') throw new TerraStaticGlbRendererError('HDR blend requires rgba16float');
  const scopes: ErrorScopeStack = { count: 0 };
  try {
    device.pushErrorScope('out-of-memory'); scopes.count += 1;
    device.pushErrorScope('validation'); scopes.count += 1;
    const encoded = rendererShader(undefined, hdrLinear ? 'hdr-linear' : 'sdr');
    const marker = 'return vec4<f32>(terraStaticLinearToSrgb(linearColor), outputAlpha);';
    if (!hdrLinear && encoded.split(marker).length !== 2) throw new TerraStaticGlbRendererError('Linear output shader seam is missing');
    const linear = hdrLinear ? encoded : encoded.replace(marker, 'return vec4<f32>(clamp(linearColor, vec3<f32>(0.0), vec3<f32>(1.0)), outputAlpha);');
    const shader = device.createShaderModule({
      label: 'Terra static linear PBR shader',
      code: bounded ? composeTerraPbrMultiLightShader(linear, 0) : linear,
    });
    const layout = device.createPipelineLayout({ bindGroupLayouts: layouts });
    const make = (transparent: boolean, mirrored: boolean, doubleSided: boolean) => device.createRenderPipeline({
      label: 'Terra static linear ' + (transparent ? 'BLEND' : 'OPAQUE/MASK') +
        (doubleSided ? ' double-sided' : '') + (mirrored ? ' mirrored' : ''),
      layout,
      vertex: { module: shader, entryPoint: 'vertexMain', buffers: [VIEWER_VERTEX_LAYOUT] },
      fragment: { module: shader, entryPoint: 'fragmentMain', targets: [{
        format,
        ...(transparent ? { blend: {
          color: { srcFactor: 'src-alpha' as const, dstFactor: 'one-minus-src-alpha' as const, operation: 'add' as const },
          alpha: { srcFactor: 'one' as const, dstFactor: 'one-minus-src-alpha' as const, operation: 'add' as const },
        } } : {}),
      }] },
      primitive: { topology: 'triangle-list', frontFace: mirrored ? 'cw' : 'ccw', cullMode: doubleSided ? 'none' : 'back' },
      depthStencil: { format: DEPTH_FORMAT, depthWriteEnabled: !transparent, depthCompare: 'less' },
    });
    // Index: mirrored + 2 * double-sided.
    const variants = (transparent: boolean) => [make(transparent, false, false), make(transparent, true, false),
      make(transparent, false, true), make(transparent, true, true)];
    const opaque = variants(false);
    const blend = variants(true);
    const errors = await popErrorScopes(device, scopes);
    const gpuError = errors.find(error => error !== null);
    if (gpuError) throw new TerraStaticGlbRendererError('Linear blend pipeline GPU error: ' + gpuError.message);
    const compilation = await readCompilationError(shader);
    if (compilation) throw new TerraStaticGlbRendererError('Linear blend shader compilation failed: ' + compilation);
    return { opaque, blend };
  } catch (error) {
    if (scopes.count > 0) await popErrorScopes(device, scopes).catch(() => []);
    throw error;
  }
}
