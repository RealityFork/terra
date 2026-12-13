/**
 * Depth-only PNT caster pipeline for the viewer's morph→skin CSM prototype.
 *
 * Group 0 reuses the active CSM map set's light-matrix bind-group layout.
 * Group 1 reuses the viewer's per-instance model layout. The position input is
 * the morph+skin output vec4 at vertex slot 0; culling stays disabled because
 * skinning can change triangle winding independently of the mesh transform.
 *
 * This pipeline does not own either bind group, mesh buffers, or the device.
 */
const CASTER_WGSL = /* wgsl */ `
struct LightUniforms {
  viewProjection: mat4x4<f32>,
}
struct ModelUniforms {
  model: mat4x4<f32>,
  normalMatrix: mat4x4<f32>,
  orientation: vec4<f32>,
}
@group(0) @binding(0) var<uniform> light: LightUniforms;
@group(1) @binding(0) var<uniform> model: ModelUniforms;

struct VertexOut {
  @builtin(position) clip: vec4<f32>,
}

@vertex
fn vertexMain(@location(0) position: vec4<f32>) -> VertexOut {
  var out: VertexOut;
  out.clip = light.viewProjection * model.model * vec4<f32>(position.xyz, 1.0);
  return out;
}
`;

export async function createViewerCsmMorphPntCasterPipeline(
  device: GPUDevice,
  lightMatrixLayout: GPUBindGroupLayout,
  modelLayout: GPUBindGroupLayout,
  options: { readonly depthBias?: number; readonly depthBiasSlopeScale?: number } = {},
): Promise<GPURenderPipeline> {
  if (!device || !lightMatrixLayout || !modelLayout) {
    throw new TypeError('CSM light-matrix and viewer model layouts are required');
  }
  const depthBias = options.depthBias ?? 0;
  const depthBiasSlopeScale = options.depthBiasSlopeScale ?? 0;
  if (!Number.isSafeInteger(depthBias) || !Number.isFinite(depthBiasSlopeScale)) {
    throw new RangeError('CSM caster depth bias must be an integer with a finite slope scale');
  }
  const module = device.createShaderModule({
    label: 'Terra morph+skin CSM depth caster WGSL',
    code: CASTER_WGSL,
  });
  const compilation = await module.getCompilationInfo();
  const errors = compilation.messages
    .filter(message => message.type === 'error')
    .map(message => `line ${message.lineNum}: ${message.message}`);
  if (errors.length > 0) {
    throw new Error('Morph+skin CSM caster WGSL compilation failed: ' + errors.join('; '));
  }

  let pushed = 0;
  const errorsInScopes: unknown[] = [];
  let pipeline: GPURenderPipeline | undefined;
  let operationError: unknown;
  try {
    device.pushErrorScope('out-of-memory');
    pushed += 1;
    device.pushErrorScope('validation');
    pushed += 1;
    const layout = device.createPipelineLayout({
      label: 'Terra morph+skin CSM depth caster pipeline layout',
      bindGroupLayouts: [lightMatrixLayout, modelLayout],
    });
    pipeline = device.createRenderPipeline({
      label: 'Terra morph+skin CSM depth caster pipeline',
      layout,
      vertex: {
        module,
        entryPoint: 'vertexMain',
        buffers: [{
          arrayStride: 16,
          attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x4' }],
        }],
      },
      primitive: {
        topology: 'triangle-list',
        cullMode: 'none',
      },
      depthStencil: {
        format: 'depth32float',
        depthWriteEnabled: true,
        depthCompare: 'less',
        depthBias,
        depthBiasSlopeScale,
      },
    });
  } catch (error) {
    operationError = error;
  }
  const pops: Promise<GPUError | null>[] = [];
  while (pushed > 0) {
    pushed -= 1;
    try { pops.push(device.popErrorScope()); }
    catch (error) { errorsInScopes.push(error); }
  }
  const settled = await Promise.allSettled(pops);
  for (const result of settled) {
    if (result.status === 'rejected') errorsInScopes.push(result.reason);
    else if (result.value) errorsInScopes.push(result.value);
  }
  if (operationError !== undefined || errorsInScopes.length > 0 || !pipeline) {
    const cause = operationError ?? errorsInScopes[0] ?? new Error('pipeline was not created');
    throw new Error('Morph+skin CSM caster pipeline setup failed: ' +
      [operationError, ...errorsInScopes].filter(value => value !== undefined)
        .map(value => value instanceof Error ? value.message : String(value)).join('; '), { cause });
  }
  return pipeline;
}
