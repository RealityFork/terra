import { composeTerraPbrMultiLightShader } from '../../gi/patch/patch-gi-pbr-bridge.ts';
import { VIEWER_VERTEX_LAYOUT } from '../../viewer/geometry/viewer-vertex-layout.ts';
import { DEPTH_FORMAT, readCompilationError, rendererShader } from './static-renderer-extension-pipelines.ts';
import { TerraStaticGlbRendererError } from './static-renderer-error.ts';
import { withTerraViewerPbrTextureUv1, TERRA_VIEWER_PBR_UV1_VERTEX_BUFFER_LAYOUT } from '../../viewer/materials/viewer-pbr-texture-uv1.ts';
import { withTerraViewerNormalOcclusionTextureUv } from '../../viewer/materials/viewer-normal-occlusion-texture-uv.ts';

import { withoutStaticCameraCutoutDiscard } from './static-renderer-camera-cutout.ts';
import { reinhardDisplayWgsl } from '../../postprocess/tone-map-shader.ts';
import { INSTANCE_MATERIAL_BYTES, MODEL_BYTES } from './static-renderer-draw-model.ts';

/** The compacted map indexes the model pool using the same record stride as the uploader. */
export function composeStaticRendererInstancedLodShader(
  normalOcclusionUv = false, baseShader = rendererShader(), uv1 = false, modelStrideBytes = MODEL_BYTES,
): string {
  if (uv1 && !normalOcclusionUv) throw new TerraStaticGlbRendererError('UV1 compact LOD requires PBR texture transforms');
  const uvSource = uv1 ? withTerraViewerPbrTextureUv1(baseShader, { allowBaseColorUv1: true }) : baseShader;
  let source = normalOcclusionUv ? withTerraViewerNormalOcclusionTextureUv(uvSource, { allowTexCoord1: uv1 }) : uvSource;
  const binding = '@group(2) @binding(0) var<uniform> model: ModelUniforms;';
  const entry = '@vertex\nfn vertexMain(input: VertexInput) -> VertexOutput {\n  var output: VertexOutput;';
  if (source.split(binding).length !== 2 || source.split(entry).length !== 2) {
    throw new TerraStaticGlbRendererError('Instanced LOD shader source markers are missing or ambiguous');
  }
  if (!Number.isSafeInteger(modelStrideBytes) || modelStrideBytes < MODEL_BYTES || modelStrideBytes % 16 !== 0) {
    throw new TerraStaticGlbRendererError('Invalid instanced model stride');
  }
  const padded = modelStrideBytes !== MODEL_BYTES;
  source = source.replace(binding,
    (padded ? 'struct InstancedModel { @size(' + modelStrideBytes + ') value: ModelUniforms };\n' : '') +
    '@group(2) @binding(0) var<storage, read> instanceModels: array<' +
    (padded ? 'InstancedModel' : 'ModelUniforms') + '>;\n' +
    '@group(2) @binding(1) var<storage, read> instanceMap: array<u32>;');
  source = source.replace(entry,
    '@vertex\nfn vertexMain(input: VertexInput, @builtin(instance_index) instanceIndex: u32) -> VertexOutput {\n' +
    '  var output: VertexOutput;\n' +
    '  if (instanceIndex >= arrayLength(&instanceMap)) { output.clipPosition = vec4<f32>(2.0, 2.0, 2.0, 1.0); return output; }\n' +
    '  let modelIndex = instanceMap[instanceIndex];\n' +
    '  if (modelIndex >= arrayLength(&instanceModels)) { output.clipPosition = vec4<f32>(2.0, 2.0, 2.0, 1.0); return output; }\n' +
    '  let model = instanceModels[modelIndex]' + (padded ? '.value' : '') + ';');
  return source;
}

function specializeUntexturedOpaque(source: string): string {
  const fallbacks = {
    baseColor: 'vec4<f32>(1.0)',
    metallicRoughness: 'vec4<f32>(1.0)',
    emissive: 'vec4<f32>(1.0)',
    normal: 'vec4<f32>(128.0 / 255.0, 128.0 / 255.0, 1.0, 1.0)',
    occlusion: 'vec4<f32>(1.0)',
  } as const;
  for (const [slot, value] of Object.entries(fallbacks)) {
    const sample = new RegExp('textureSample\\(' + slot + 'Texture, ' + slot + 'Sampler, [a-zA-Z_][a-zA-Z0-9_.]*\\)', 'g');
    if (Array.from(source.matchAll(sample)).length !== 1) {
      throw new TerraStaticGlbRendererError('Missing instanced material sample for ' + slot);
    }
    source = source.replace(sample, value);
  }
  const alphaTest = '  if (material.alpha.x > 0.5 && material.alpha.x < 1.5 && alpha < material.alpha.y) {\n    discard;\n  }\n';
  if (source.split(alphaTest).length !== 2) throw new TerraStaticGlbRendererError('Missing instanced material alpha seam');
  return source.replace(alphaTest, '');
}

/** Fetch material factors only for shaded fragments. Only the slot ID crosses the rasterizer. */
function withInstanceMaterial(source: string, stride: number): string {
  if (stride < INSTANCE_MATERIAL_BYTES) throw new TerraStaticGlbRendererError('Instance material exceeds model stride');
  // Missing COLOR_0 and TANGENT have the same defaults in source and generated LOD buffers.
  // Remove their interpolators as well as their vertex fetches for this variant.
  return withoutStaticCameraCutoutDiscard(source)
    .replace(/^  @location\(3\) worldTangent:.*\n|^  @location\(4\) tangentSign:.*\n|^  @location\(5\) color:.*\n|^  @location\(7\) cutoutCandidate:.*\n/gm, '')
    .replace(/^  output\.(?:worldTangent|tangentSign|color|cutoutCandidate) = .*\n/gm, '')
    // This variant reads only engine-owned, compacted slots. Both the CPU and GPU producers
    // bound their emitted indices to the model pool and the active draw's instance range.
    .replace(/^  if \((?:instanceIndex|modelIndex) >= arrayLength\([^\n]+return output; \}\n/gm, '')
    .replace('  @location(2) uv: vec2<f32>,\n', '')
    .replace('  @location(3) tangent: vec4<f32>,\n', '')
    .replace('  @location(4) color: vec4<f32>,\n', '')
    .replace('output.uv = input.uv;', 'output.uv = vec2f(0.0);')
    // The projected tangent and the bitangent are both zero on this path.
    // Keep the normal texture fallback and its scale identical to the full PBR shader.
    .replace('  let projectedTangent = input.worldTangent - normal * dot(normal, input.worldTangent);\n', '')
    .replace(`  let tangent = safeNormalize(projectedTangent, tangentFallback);
  let bitangent = input.tangentSign * cross(normal, tangent);
  normal = safeNormalize(
    tangent * tangentNormal.x + bitangent * tangentNormal.y + normal * tangentNormal.z,
    normal,
  );`, '  normal = safeNormalize(tangentFallback * tangentNormal.x + normal * tangentNormal.z, normal);')
    .replaceAll('input.color.', 'vec4f(1.0).')
    .replace('@size(' + stride + ') value: ModelUniforms', 'value: ModelUniforms, baseColor: vec4f, emissive: vec4f, @size(' +
      (stride - INSTANCE_MATERIAL_BYTES + 16) + ') factors: vec4f')
    .replace('struct VertexOutput {', `struct VertexOutput {
  @location(3) @interpolate(flat) materialSlot: u32,`)
    .replace('  let model = instanceModels[modelIndex].value;', `  let model = instanceModels[modelIndex].value;
  output.materialSlot = modelIndex;`)
    .replaceAll('material.baseColorFactor', 'instanceModels[input.materialSlot].baseColor')
    .replaceAll('material.emissiveFactor', 'instanceModels[input.materialSlot].emissive')
    .replaceAll('material.factors', 'instanceModels[input.materialSlot].factors');
}

interface InstancedPipelineVariants {
  readonly normal: GPURenderPipeline;
  readonly mirrored: GPURenderPipeline;
  readonly doubleSided: GPURenderPipeline;
  readonly doubleSidedMirrored: GPURenderPipeline;
}

export interface StaticRendererInstancedLodPipelines extends InstancedPipelineVariants {
  readonly modelLayout: GPUBindGroupLayout;
  readonly untexturedOpaque?: InstancedPipelineVariants;
  readonly displayOpaque?: InstancedPipelineVariants;
  readonly instanceSlotBuffer?: number;
}

export interface InstancedLodPipelineOptions {
  readonly format: GPUTextureFormat;
  readonly sceneLayout: GPUBindGroupLayout;
  readonly materialLayout: GPUBindGroupLayout;
  readonly normalOcclusionUv?: boolean;
  readonly hdrLinear?: boolean;
  readonly lightLayout?: GPUBindGroupLayout;
  readonly sharedModelLayout?: GPUBindGroupLayout;
  readonly uv1?: boolean;
  readonly modelStrideBytes?: number;
  readonly untexturedOpaque?: boolean | 'instance-material';
  readonly displayFormat?: GPUTextureFormat;
}

/** Pipelines own no destructible buffers. Scene and material layouts are borrowed. */
export async function createStaticRendererInstancedLodPipelines(
  device: GPUDevice, options: InstancedLodPipelineOptions,
): Promise<StaticRendererInstancedLodPipelines> {
  const {
    format, sceneLayout, materialLayout, normalOcclusionUv = false, hdrLinear = false,
    lightLayout, sharedModelLayout, uv1 = false, modelStrideBytes = MODEL_BYTES, untexturedOpaque = false,
    displayFormat,
  } = options;
  if (hdrLinear && format !== 'rgba16float') throw new TerraStaticGlbRendererError('HDR compact LOD requires rgba16float target');
  if (device.limits.maxStorageBuffersPerShaderStage < 2 || device.limits.maxBindGroups < (lightLayout ? 4 : 3)) {
    throw new TerraStaticGlbRendererError('Compact LOD requires two vertex storage buffers and three bind groups');
  }
  let scopes = 0;
  try {
    device.pushErrorScope('out-of-memory'); scopes++;
    device.pushErrorScope('validation'); scopes++;
    const baseSource = composeStaticRendererInstancedLodShader(normalOcclusionUv, rendererShader(undefined, hdrLinear ? 'hdr-linear' : 'sdr'), uv1, modelStrideBytes);
    const createPbrModule = (source: string, label: string) => device.createShaderModule({
      label, code: lightLayout ? composeTerraPbrMultiLightShader(source, 0) : source,
    });
    const shader = createPbrModule(baseSource, 'Terra compact LOD PBR shader');
    let opaqueSource = untexturedOpaque ? specializeUntexturedOpaque(baseSource) : undefined;
    if (opaqueSource && untexturedOpaque === 'instance-material') opaqueSource = withInstanceMaterial(opaqueSource, modelStrideBytes);
    const slotBuffer = uv1 ? 2 : 1;
    const instanceSlotBuffer = displayFormat && device.limits.maxVertexBuffers > slotBuffer && device.limits.maxVertexAttributes >= 7
      ? slotBuffer : undefined;
    if (opaqueSource && instanceSlotBuffer !== undefined) {
      opaqueSource = opaqueSource.replace('struct VertexInput {', 'struct VertexInput { @location(6) instanceSlot: u32,')
        .replace('let modelIndex = instanceMap[instanceIndex];', 'let modelIndex = input.instanceSlot;');
    }
    if (opaqueSource && displayFormat) {
      opaqueSource = reinhardDisplayWgsl + '\noverride encodeDisplay: bool = false;\n' +
        opaqueSource.replace('  return vec4<f32>(linearColor, outputAlpha);',
          '  if (encodeDisplay) { return vec4f(terraReinhardDisplay(quantizeToF16(linearColor)), 1.0); }\n  return vec4f(linearColor, outputAlpha);');
    }
    const opaqueShader = opaqueSource && createPbrModule(opaqueSource, 'Terra untextured instanced PBR shader');
    const modelLayout = sharedModelLayout ?? device.createBindGroupLayout({
      label: 'Terra compact LOD model and instance map',
      entries: [
        { binding: 0, visibility: untexturedOpaque === 'instance-material' ? GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT : GPUShaderStage.VERTEX,
          buffer: { type: 'read-only-storage', minBindingSize: modelStrideBytes } },
        { binding: 1, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage', minBindingSize: 4 } },
      ],
    });
    const layout = device.createPipelineLayout({ bindGroupLayouts: [sceneLayout, materialLayout, modelLayout, ...(lightLayout ? [lightLayout] : [])] });
    const descriptor: GPURenderPipelineDescriptor = {
      label: 'Terra compact LOD OPAQUE PBR',
      layout,
      vertex: { module: shader, entryPoint: 'vertexMain', buffers: [VIEWER_VERTEX_LAYOUT, ...(uv1 ? [TERRA_VIEWER_PBR_UV1_VERTEX_BUFFER_LAYOUT] : [])] },
      fragment: { module: shader, entryPoint: 'fragmentMain', targets: [{ format }] },
      primitive: { topology: 'triangle-list', frontFace: 'ccw', cullMode: 'back' },
      depthStencil: { format: DEPTH_FORMAT, depthWriteEnabled: true, depthCompare: 'less' },
    };
    const variants = (description: GPURenderPipelineDescriptor, label: string): InstancedPipelineVariants => ({
      normal: device.createRenderPipeline(description),
      mirrored: device.createRenderPipeline({
        ...description, label: label + ' mirrored OPAQUE PBR',
        primitive: { topology: 'triangle-list', frontFace: 'cw', cullMode: 'back' },
      }),
      doubleSided: device.createRenderPipeline({
        ...description, label: label + ' double-sided OPAQUE PBR',
        primitive: { topology: 'triangle-list', frontFace: 'ccw', cullMode: 'none' },
      }),
      doubleSidedMirrored: device.createRenderPipeline({
        ...description, label: label + ' mirrored double-sided OPAQUE PBR',
        primitive: { topology: 'triangle-list', frontFace: 'cw', cullMode: 'none' },
      }),
    });
    const opaqueVertex = { ...descriptor.vertex, module: opaqueShader || shader };
    if (untexturedOpaque === 'instance-material') {
      const [geometry, ...extra] = Array.from(descriptor.vertex.buffers!);
      opaqueVertex.buffers = [{ ...geometry!, attributes: Array.from(geometry!.attributes).slice(0, 2) }, ...extra,
        ...(instanceSlotBuffer !== undefined ? [{ arrayStride: 4, stepMode: 'instance' as const,
          attributes: [{ shaderLocation: 6, offset: 0, format: 'uint32' as const }] }] : [])];
    }
    const standard = variants(descriptor, 'Terra compact LOD');
    const untextured = !opaqueShader ? undefined : variants({
      ...descriptor, label: 'Terra untextured instanced OPAQUE PBR',
      vertex: opaqueVertex,
      fragment: { ...descriptor.fragment!, module: opaqueShader },
    }, 'Terra untextured instanced');
    const display = !displayFormat || !opaqueShader ? undefined : variants({
      ...descriptor, label: 'Terra opaque Reinhard display',
      vertex: opaqueVertex,
      fragment: { module: opaqueShader, entryPoint: 'fragmentMain', constants: { encodeDisplay: 1 }, targets: [{ format: displayFormat }] },
    }, 'Terra opaque Reinhard display');
    const errors: (GPUError | null)[] = [];
    while (scopes > 0) { scopes--; errors.push(await device.popErrorScope()); }
    const error = errors.find(value => value !== null);
    if (error) throw new TerraStaticGlbRendererError('Compact LOD pipeline setup failed: ' + error.message);
    const compilation = await readCompilationError(shader);
    if (compilation) throw new TerraStaticGlbRendererError('Compact LOD shader compilation failed: ' + compilation);
    if (opaqueShader) {
      const error = await readCompilationError(opaqueShader);
      if (error) throw new TerraStaticGlbRendererError('Untextured instanced PBR compilation failed: ' + error);
    }
    return { modelLayout, ...standard, untexturedOpaque: untextured, displayOpaque: display, instanceSlotBuffer };
  } catch (error) {
    while (scopes > 0) { scopes--; await device.popErrorScope().catch(() => undefined); }
    throw error;
  }
}
