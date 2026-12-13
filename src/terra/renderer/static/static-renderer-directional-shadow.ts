import { createDirectionalShadowMap, directionalShadowPcfWgsl, type DirectionalShadowMap } from '../../lighting/shadows/directional-shadow.ts';
import { composeTerraPbrMultiLightShader } from '../../gi/patch/patch-gi-pbr-bridge.ts';
import { composeTerraViewerTexturedIorSpecularShader } from '../../viewer/materials/viewer-ior-specular-pbr.ts';
import { createViewerSkinnedPntNormalMapVertexBufferLayouts } from '../../viewer/animation/viewer-skinning-pnt-normal-map-plan.ts';
import { terraViewerShadowShader } from '../../viewer/materials/viewer-shader.ts';
import { withTerraStaticReceiverPlaneShadow } from './static-renderer-receiver-plane-shadow.ts';
import { VIEWER_VERTEX_LAYOUT } from '../../viewer/geometry/viewer-vertex-layout.ts';
import { DEPTH_FORMAT, rendererShader, readCompilationError, popErrorScopes, type ErrorScopeStack } from './static-renderer-extension-pipelines.ts';
import { TerraStaticGlbRendererError } from './static-renderer-error.ts';
import { withTerraViewerNormalOcclusionTextureUv } from '../../viewer/materials/viewer-normal-occlusion-texture-uv.ts';
import { withTerraViewerPbrTextureUv1, TERRA_VIEWER_PBR_UV1_VERTEX_BUFFER_LAYOUT } from '../../viewer/materials/viewer-pbr-texture-uv1.ts';
import { composeStaticRendererInstancedLodShader } from './static-renderer-instanced-lod-pipeline.ts';

import { composeStaticSurfaceGiShader, STATIC_SURFACE_GI_VERTEX_LAYOUT } from '../../gi/static-surface-shader.ts';

function indexedCasterWgsl(uv1: boolean, instanced: boolean, stride: number): string {
  const instanceInput = instanced ? ', @builtin(instance_index) instance: u32' : '';
  const selectModel = instanced ? `let model = instanceModels[instanceMap[instance]]${stride === 144 ? '' : '.value'};` : '';
  return `
struct TerraIndexedShadowVaryings {
  @builtin(position) clip: vec4<f32>,
  @location(0) uv: vec2<f32>,
  @location(1) alpha: f32,
  ${uv1 ? '@location(2) uv1: vec2<f32>,' : ''}
}
@vertex fn terraIndexedShadowVertex(input: VertexInput${instanceInput}) -> TerraIndexedShadowVaryings {
  ${selectModel}
  let world = model.model * vec4<f32>(input.position, 1.0);
  return TerraIndexedShadowVaryings(shadowLight.lightViewProjection * world, input.uv, input.color.a${uv1 ? ', input.uv1' : ''});
}
@fragment fn terraIndexedShadowMask(input: TerraIndexedShadowVaryings) {
  let sourceUv = ${uv1 ? 'select(input.uv, input.uv1, material.baseColorUvRow0.w > 0.5)' : 'input.uv'};
  let uv = vec2<f32>(dot(material.baseColorUvRow0.xyz, vec3<f32>(sourceUv, 1.0)),
    dot(material.baseColorUvRow1.xyz, vec3<f32>(sourceUv, 1.0)));
  let alpha = material.baseColorFactor.a * textureSample(baseColorTexture, baseColorSampler, uv).a * input.alpha;
  if (alpha < material.alpha.y) { discard; }
}
`;
}

/** The first light in the GI packet is the sun. Keep its visibility separate from indirect radiance and other lights. */
export function composeStaticPatchGiDirectionalShadow(source: string, receiverPlanePcf: boolean): string {
  const vertex = 'struct VertexInput {';
  const parameter = '  worldPosition: vec3<f32>,\n) -> vec3<f32> {';
  const directional = '        irradiance, 1.0, 1024.0);';
  const direct = `  let direct = terraPatchGiPbrDirect(
    baseColorLinear, metallic, roughness, normal, viewDirection, input.worldPosition);`;
  for (const marker of [vertex, parameter, directional, direct]) {
    if (source.split(marker).length !== 2) throw new TerraStaticGlbRendererError('Patch GI directional shadow shader seam is missing or ambiguous');
  }
  const shadow = directionalShadowPcfWgsl
    .replace('@group(0) @binding(0)', '@group(0) @binding(3)')
    .replace('@group(0) @binding(1)', '@group(0) @binding(4)');
  const shader = source.replace(vertex, `
struct ShadowLightUniforms { lightViewProjection: mat4x4<f32> };
@group(0) @binding(2) var<uniform> shadowLight: ShadowLightUniforms;
${shadow}
${vertex}`)
    .replace(parameter, '  worldPosition: vec3<f32>,\n  sunVisibility: f32,\n) -> vec3<f32> {')
    .replace(directional, '        irradiance * select(1.0, sunVisibility, index == 0u), 1.0, 1024.0);')
    .replace(direct, `  let shadowClip = shadowLight.lightViewProjection * vec4<f32>(input.worldPosition, 1.0);
  let sunVisibility = terraDirectionalShadow(shadowClip, 0.001);
  let direct = terraPatchGiPbrDirect(
    baseColorLinear, metallic, roughness, normal, viewDirection, input.worldPosition, sunVisibility);`);
  return receiverPlanePcf ? withTerraStaticReceiverPlaneShadow(shader) : shader;
}

export interface TerraStaticDirectionalShadowResources {
  /** Indexed by mirrored + 2 * double-sided + 4 * alpha-masked. */
  readonly indexedCasterPipelines?: readonly GPURenderPipeline[];
  /** Instanced casters reuse the resident source instance map, including off-camera draws. */
  readonly compactCasterPipelines?: readonly GPURenderPipeline[];
  readonly skinnedCasterPipeline?: GPURenderPipeline;
  readonly skinnedReceiverPipeline?: GPURenderPipeline;
  readonly texturedSpecularCasterPipelines?: readonly GPURenderPipeline[];
  readonly texturedSpecularPipelines?: readonly GPURenderPipeline[];
  readonly bakedSurfacePipelines?: readonly GPURenderPipeline[];
  readonly map: DirectionalShadowMap;
  readonly lightBuffer: GPUBuffer;
  readonly lightMatrixLayout: GPUBindGroupLayout;
  readonly lightMatrixGroup: GPUBindGroup;
  readonly sceneGroup: GPUBindGroup;
  readonly shadowGroup: GPUBindGroup;
  /** Indexed by mirrored + 2 * double-sided. */
  readonly pipelines: readonly GPURenderPipeline[];
  /** Linear-output OPAQUE/MASK and BLEND receivers for mixed-alpha scenes. */
  readonly linearPipelines?: readonly GPURenderPipeline[];
  readonly blendPipelines?: readonly GPURenderPipeline[];
  /** Compact source-shadow receiver variants indexed by mirrored + 2 * double-sided. */
  readonly compactPipelines?: readonly GPURenderPipeline[];
  /** UV1 receiver variants use the same sidedness/winding ordering. */
  readonly uv1Pipelines?: readonly GPURenderPipeline[];
  readonly uv1CompactPipelines?: readonly GPURenderPipeline[];
  destroy(): void;
}

/** Receiver resources share the renderer's existing scene/material/model buffers. */
export async function createTerraStaticDirectionalShadowResources(
  device: GPUDevice, format: GPUTextureFormat, size: number,
  inputs: { readonly sceneBuffer: GPUBuffer; readonly sceneBytes: number;
    readonly shBuffer: GPUBuffer; readonly shBytes: number;
    readonly materialLayout: GPUBindGroupLayout; readonly modelLayout: GPUBindGroupLayout;
    readonly normalOcclusionUv?: boolean; readonly compactModelLayout?: GPUBindGroupLayout;
    readonly uv1?: boolean; readonly comparisonFilter?: 'nearest' | 'linear';
    readonly receiverPlanePcf?: boolean; readonly hdrLinear?: boolean; readonly blendFormat?: GPUTextureFormat; readonly bakedSurfaceGi?: boolean;
    readonly indexedCasters?: true; readonly mixedSceneCasters?: true; readonly compactModelStride?: number;
    readonly directLightBuffer?: GPUBuffer; readonly skinnedMeshes?: boolean;
    readonly texturedSpecularLayout?: GPUBindGroupLayout },
): Promise<TerraStaticDirectionalShadowResources> {
  if (inputs.uv1 && !inputs.normalOcclusionUv) throw new TerraStaticGlbRendererError('UV1 shadow receiver requires PBR texture transforms');
  if (inputs.hdrLinear && format !== 'rgba16float') throw new TerraStaticGlbRendererError('HDR directional shadow requires rgba16float target');
  let map: DirectionalShadowMap | undefined;
  let lightBuffer: GPUBuffer | undefined;
  const scopes: ErrorScopeStack = { count: 0 };
  try {
    map = await createDirectionalShadowMap(device, { width: size, height: size, respectSidedness: true, comparisonFilter: inputs.comparisonFilter });
    device.pushErrorScope('out-of-memory'); scopes.count += 1;
    device.pushErrorScope('validation'); scopes.count += 1;
    const marker = '  if (material.alpha.x < 0.5) {';
    if (terraViewerShadowShader.split(marker).length !== 2) throw new TerraStaticGlbRendererError('Directional shadow alpha seam is missing');
    let receiverShader = terraViewerShadowShader.replace(marker, '  if (material.alpha.x < 1.5) {');
    if (inputs.directLightBuffer) {
      const sun = '    linearRadiance = directionalDirect *';
      if (receiverShader.split(sun).length !== 2) throw new TerraStaticGlbRendererError('Directional shadow light seam is missing');
      receiverShader = composeTerraPbrMultiLightShader(receiverShader, 2).replace(sun, '    linearRadiance += directionalDirect *');
    }
    const composed = rendererShader(inputs.receiverPlanePcf ? withTerraStaticReceiverPlaneShadow(receiverShader) : receiverShader,
      inputs.hdrLinear ? 'hdr-linear' : 'sdr');
    const shader = device.createShaderModule({ label: 'Terra static directional shadow receiver',
      code: inputs.normalOcclusionUv ? withTerraViewerNormalOcclusionTextureUv(composed) : composed });
    let linearShader: GPUShaderModule | undefined;
    if (inputs.blendFormat) {
    const blendReceiver = receiverShader.replace('  if (material.alpha.x < 1.5) {', '  if (material.alpha.x < 2.5) {');
    if (blendReceiver === receiverShader) throw new TerraStaticGlbRendererError('Directional shadow blend alpha seam is missing');
    let linearSource = rendererShader(inputs.receiverPlanePcf ? withTerraStaticReceiverPlaneShadow(blendReceiver) : blendReceiver,
      inputs.hdrLinear ? 'hdr-linear' : 'sdr');
    if (!inputs.hdrLinear) {
      const marker = 'return vec4<f32>(terraStaticLinearToSrgb(linearColor), outputAlpha);';
      if (linearSource.split(marker).length !== 2) throw new TerraStaticGlbRendererError('Directional shadow linear output seam is missing');
      linearSource = linearSource.replace(marker, 'return vec4<f32>(clamp(linearColor, vec3<f32>(0.0), vec3<f32>(1.0)), outputAlpha);');
    }
    linearShader = device.createShaderModule({label:'Terra static directional shadow linear blend receiver',code:linearSource});
    }
    const sceneLayout = device.createBindGroupLayout({ entries: [
      { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform', minBindingSize: inputs.sceneBytes } },
      { binding: 1, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform', minBindingSize: inputs.shBytes } },
      { binding: 2, visibility: GPUShaderStage.FRAGMENT | (inputs.indexedCasters ? GPUShaderStage.VERTEX : 0),
        buffer: { type: 'uniform', minBindingSize: 96 } },
    ] });
    const shadowLayout = device.createBindGroupLayout({ entries: [
      { binding: 0, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'depth' } },
      { binding: 1, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'comparison' } },
      ...(inputs.directLightBuffer ? [{ binding: 2, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'read-only-storage' as const } }] : []),
    ] });
    const pipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [sceneLayout, inputs.materialLayout, inputs.modelLayout, shadowLayout] });
    lightBuffer = device.createBuffer({ label: 'Terra static directional light uniform', size: 96,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const lightMatrixLayout = device.createBindGroupLayout({ entries: [
      { binding: 0, visibility: GPUShaderStage.VERTEX, buffer: { type: 'uniform', minBindingSize: 64 } },
    ] });
    const lightMatrixGroup = device.createBindGroup({ layout: lightMatrixLayout, entries: [
      { binding: 0, resource: { buffer: lightBuffer, size: 64 } },
    ] });
    const sceneGroup = device.createBindGroup({ layout: sceneLayout, entries: [
      { binding: 0, resource: { buffer: inputs.sceneBuffer, size: inputs.sceneBytes } },
      { binding: 1, resource: { buffer: inputs.shBuffer, size: inputs.shBytes } },
      { binding: 2, resource: { buffer: lightBuffer, size: 96 } },
    ] });
    const shadowGroup = device.createBindGroup({ layout: shadowLayout, entries: [
      { binding: 0, resource: map.depthView }, { binding: 1, resource: map.comparisonSampler },
      ...(inputs.directLightBuffer ? [{ binding: 2, resource: { buffer: inputs.directLightBuffer } }] : []),
    ] });
    const make = (mirrored: boolean, doubleSided: boolean, module = shader, layout = pipelineLayout, uv1 = false, targetFormat = format, transparent = false, bakedSurface = false, skinned = false) => device.createRenderPipeline({
      label: 'Terra static directional shadow receiver' + (mirrored ? ' mirrored' : '') + (doubleSided ? ' double-sided' : ''),
      layout,
      vertex: { module, entryPoint: 'vertexMain', buffers: skinned ? createViewerSkinnedPntNormalMapVertexBufferLayouts() : [VIEWER_VERTEX_LAYOUT, ...(uv1 ? [TERRA_VIEWER_PBR_UV1_VERTEX_BUFFER_LAYOUT] : []), ...(bakedSurface ? [STATIC_SURFACE_GI_VERTEX_LAYOUT] : [])] },
      fragment: { module, entryPoint: 'fragmentMain', targets: [{ format:targetFormat,
        ...(transparent ? {blend:{
          color:{srcFactor:'src-alpha' as const,dstFactor:'one-minus-src-alpha' as const,operation:'add' as const},
          alpha:{srcFactor:'one' as const,dstFactor:'one-minus-src-alpha' as const,operation:'add' as const},
        }} : {}),
      }] },
      primitive: { topology: 'triangle-list', frontFace: mirrored ? 'cw' : 'ccw', cullMode: doubleSided ? 'none' : 'back' },
      depthStencil: { format: DEPTH_FORMAT, depthWriteEnabled: !transparent, depthCompare: 'less' },
    });
    let indexedCasterPipelines: GPURenderPipeline[] | undefined;
    let compactCasterPipelines: GPURenderPipeline[] | undefined;
    const casterModules: GPUShaderModule[] = [];
    if (inputs.indexedCasters) {
      const uv1 = !!(inputs.mixedSceneCasters && inputs.uv1);
      const stride = inputs.compactModelStride ?? 144;
      const casts = (model: GPUBindGroupLayout, instanced: boolean) => {
        // UV1 selection happens in the MASK fragment stage, using the same material rows as color.
        const source = instanced ? composeStaticRendererInstancedLodShader(uv1, terraViewerShadowShader, uv1, stride) :
          uv1 ? withTerraViewerPbrTextureUv1(terraViewerShadowShader, { allowBaseColorUv1: true }) : terraViewerShadowShader;
        const label = instanced ? 'Terra instanced directional shadow caster' : 'Terra indexed directional shadow caster';
        const module = device.createShaderModule({
          label, code: source + indexedCasterWgsl(uv1, instanced, stride),
        });
        casterModules.push(module);
        const layout = device.createPipelineLayout({ bindGroupLayouts: [sceneLayout, inputs.materialLayout, model] });
        return Array.from({ length: 8 }, (_, index) => device.createRenderPipeline({
          label: label + ' ' + index,
          layout,
          vertex: { module, entryPoint: 'terraIndexedShadowVertex', buffers: [VIEWER_VERTEX_LAYOUT, ...(uv1 ? [TERRA_VIEWER_PBR_UV1_VERTEX_BUFFER_LAYOUT] : [])] },
          ...((index & 4) ? { fragment: { module, entryPoint: 'terraIndexedShadowMask', targets: [] } } : {}),
          primitive: { topology: 'triangle-list', frontFace: index & 1 ? 'cw' : 'ccw', cullMode: index & 2 ? 'none' : 'back' },
          depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'less' },
        }));
      };
      indexedCasterPipelines = casts(inputs.modelLayout, false);
      if (inputs.mixedSceneCasters && inputs.compactModelLayout) compactCasterPipelines = casts(inputs.compactModelLayout, true);
    }
    const pipelines = [make(false, false), make(true, false), make(false, true), make(true, true)];
    const skinnedReceiverPipeline = inputs.skinnedMeshes
      ? make(false, true, shader, pipelineLayout, false, format, false, false, true) : undefined;
    let skinnedCasterPipeline: GPURenderPipeline | undefined;
    let texturedSpecularCasterPipelines: GPURenderPipeline[] | undefined;
    let texturedSpecularPipelines: GPURenderPipeline[] | undefined;
    if (inputs.skinnedMeshes || inputs.texturedSpecularLayout) {
      const module = device.createShaderModule({ label: 'Terra opaque static and deformed shadow casters', code: `
@group(0) @binding(0) var<uniform> lightViewProjection: mat4x4f;
@group(1) @binding(0) var<uniform> modelToWorld: mat4x4f;
@vertex fn main(@location(0) position: vec3f) -> @builtin(position) vec4f {
  return lightViewProjection * modelToWorld * vec4f(position, 1.0);
}` });
      casterModules.push(module);
      const layout = device.createPipelineLayout({ bindGroupLayouts: [lightMatrixLayout, inputs.modelLayout] });
      const cast = (stride: number, mirrored: boolean, doubleSided: boolean) => device.createRenderPipeline({
        label: stride === 16 ? 'Terra deformed directional shadow caster' : 'Terra opaque extension directional shadow caster',
        layout, vertex: { module, entryPoint: 'main', buffers: [
          { arrayStride: stride, attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x3' }] },
        ] },
        primitive: { topology: 'triangle-list', frontFace: mirrored ? 'cw' : 'ccw', cullMode: doubleSided ? 'none' : 'back' },
        depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'less' },
      });
      if (inputs.skinnedMeshes) skinnedCasterPipeline = cast(16, false, true);
      if (inputs.texturedSpecularLayout) texturedSpecularCasterPipelines = [0, 1, 2, 3].map(i => cast(VIEWER_VERTEX_LAYOUT.arrayStride, !!(i & 1), !!(i & 2)));
    }
    if (inputs.texturedSpecularLayout) {
      let specular = composeTerraViewerTexturedIorSpecularShader(terraViewerShadowShader)
        .replace('let directionalDirect = terraPbrDirectLighting(', 'let directionalDirect = terraGltfIorSpecularDirectLighting(')
        .replace('baseColorLinear, metallic, roughness, normal, viewDirection, lightDirection,',
          'baseColorLinear, metallic, roughness, dielectricF0, specularStrength, normal, viewDirection, lightDirection,');
      if (inputs.directLightBuffer) {
        specular = composeTerraPbrMultiLightShader(specular, 2, 'ior-specular-textured')
          .replace('linearRadiance = directionalDirect *', 'linearRadiance += directionalDirect *');
      }
      const source = inputs.receiverPlanePcf ? withTerraStaticReceiverPlaneShadow(specular) : specular;
      const module = device.createShaderModule({ label: 'Terra textured specular shadow receiver',
        code: rendererShader(source, inputs.hdrLinear ? 'hdr-linear' : 'sdr') });
      casterModules.push(module);
      const layout = device.createPipelineLayout({ bindGroupLayouts: [sceneLayout, inputs.texturedSpecularLayout, inputs.modelLayout, shadowLayout] });
      texturedSpecularPipelines = [0, 1, 2, 3].map(i => make(!!(i & 1), !!(i & 2), module, layout));
    }
    const bakedShader = inputs.bakedSurfaceGi ? device.createShaderModule({label:'Terra static surface GI receiver',
      code:composeStaticSurfaceGiShader(inputs.normalOcclusionUv ? withTerraViewerNormalOcclusionTextureUv(composed) : composed)}) : undefined;
    const bakedSurfacePipelines = bakedShader ? [0,1,2,3].map(i =>
      make((i&1)!==0, (i&2)!==0, bakedShader, pipelineLayout, false, format, false, true)) : undefined;
    const variants = (transparent:boolean) => [make(false,false,linearShader!,pipelineLayout,false,inputs.blendFormat!,transparent),
      make(true,false,linearShader!,pipelineLayout,false,inputs.blendFormat!,transparent),
      make(false,true,linearShader!,pipelineLayout,false,inputs.blendFormat!,transparent),
      make(true,true,linearShader!,pipelineLayout,false,inputs.blendFormat!,transparent)];
    const linearPipelines=linearShader ? variants(false) : undefined, blendPipelines=linearShader ? variants(true) : undefined;
    let compactShader: GPUShaderModule | undefined;
    let compactPipelines: readonly GPURenderPipeline[] | undefined;
    if (inputs.compactModelLayout) {
      compactShader = device.createShaderModule({ label: 'Terra compact directional shadow receiver',
        code: composeStaticRendererInstancedLodShader(inputs.normalOcclusionUv === true, composed, false, inputs.compactModelStride) });
      const compactLayout = device.createPipelineLayout({ bindGroupLayouts: [sceneLayout, inputs.materialLayout, inputs.compactModelLayout, shadowLayout] });
      compactPipelines = [make(false, false, compactShader, compactLayout), make(true, false, compactShader, compactLayout),
        make(false, true, compactShader, compactLayout), make(true, true, compactShader, compactLayout)];
    }
    let uv1Shader: GPUShaderModule | undefined;
    let uv1CompactShader: GPUShaderModule | undefined;
    let uv1Pipelines: readonly GPURenderPipeline[] | undefined;
    let uv1CompactPipelines: readonly GPURenderPipeline[] | undefined;
    if (inputs.uv1) {
      const uv1Source = withTerraViewerPbrTextureUv1(composed, { allowBaseColorUv1: true });
      uv1Shader = device.createShaderModule({ label: 'Terra UV1 directional shadow receiver',
        code: withTerraViewerNormalOcclusionTextureUv(uv1Source, { allowTexCoord1: true }) });
      uv1Pipelines = [make(false, false, uv1Shader, pipelineLayout, true), make(true, false, uv1Shader, pipelineLayout, true),
        make(false, true, uv1Shader, pipelineLayout, true), make(true, true, uv1Shader, pipelineLayout, true)];
      if (inputs.compactModelLayout) {
        uv1CompactShader = device.createShaderModule({ label: 'Terra UV1 compact directional shadow receiver',
          code: composeStaticRendererInstancedLodShader(true, composed, true, inputs.compactModelStride) });
        const compactLayout = device.createPipelineLayout({ bindGroupLayouts: [sceneLayout, inputs.materialLayout, inputs.compactModelLayout, shadowLayout] });
        uv1CompactPipelines = [make(false, false, uv1CompactShader, compactLayout, true), make(true, false, uv1CompactShader, compactLayout, true),
          make(false, true, uv1CompactShader, compactLayout, true), make(true, true, uv1CompactShader, compactLayout, true)];
      }
    }
    const errors = await popErrorScopes(device, scopes);
    const gpuError = errors.find(error => error !== null);
    if (gpuError) throw new TerraStaticGlbRendererError('Directional shadow pipeline GPU error: ' + gpuError.message);
    const compilation = await readCompilationError(shader);
    if (compilation) throw new TerraStaticGlbRendererError('Directional shadow shader compilation failed: ' + compilation);
    if (linearShader) {
      const linearCompilation = await readCompilationError(linearShader);
      if (linearCompilation) throw new TerraStaticGlbRendererError('Directional shadow blend shader compilation failed: ' + linearCompilation);
    }
    if (compactShader) {
      const compactCompilation = await readCompilationError(compactShader);
      if (compactCompilation) throw new TerraStaticGlbRendererError('Compact directional shadow shader compilation failed: ' + compactCompilation);
    }
    if (bakedShader) {
      const issue = await readCompilationError(bakedShader);
      if (issue) throw new TerraStaticGlbRendererError('Surface GI shader compilation failed: ' + issue);
    }
    for (const module of [uv1Shader, uv1CompactShader, ...casterModules]) {
      if (module) {
        const issue = await readCompilationError(module);
        if (issue) throw new TerraStaticGlbRendererError('UV1 directional shadow shader compilation failed: ' + issue);
      }
    }
    const ownedMap = map;
    const ownedLight = lightBuffer;
    let destroyed = false;
    return { map: ownedMap, lightBuffer: ownedLight, lightMatrixLayout, lightMatrixGroup, sceneGroup, shadowGroup, pipelines,
      indexedCasterPipelines, compactCasterPipelines, skinnedCasterPipeline, skinnedReceiverPipeline, texturedSpecularCasterPipelines, texturedSpecularPipelines,
      bakedSurfacePipelines, linearPipelines, blendPipelines, compactPipelines, uv1Pipelines, uv1CompactPipelines,
      destroy() { if (destroyed) return; destroyed = true; ownedMap.destroy(); ownedLight.destroy(); } };
  } catch (error) {
    if (scopes.count > 0) await popErrorScopes(device, scopes).catch(() => []);
    try { map?.destroy(); } catch { /* preserve failure */ }
    try { lightBuffer?.destroy(); } catch { /* preserve failure */ }
    throw error;
  }
}
