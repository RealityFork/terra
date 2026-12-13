import type { RendererPatchGiLayouts } from './static-renderer-color-frame.ts';
import { SCENE_BYTES, DIFFUSE_SH_BYTES } from './static-renderer-frame-input.ts';
import { MODEL_BYTES } from './static-renderer-draw-model.ts';
import type { RendererLayouts } from './static-renderer-state.ts';
import { staticRendererTransmissionBackgroundLayoutEntries, staticRendererTransmissionMaterialLayoutEntries } from './static-renderer-transmission.ts';
import { composeTerraViewerBoundedTransmissionShader, terraViewerTransmissionShader } from '../../viewer/materials/viewer-transmission-shader.ts';
import { packViewerNormalOcclusionUvRows, withTerraViewerNormalOcclusionTextureUv } from '../../viewer/materials/viewer-normal-occlusion-texture-uv.ts';
import { withTerraViewerPbrTextureUv1, TERRA_VIEWER_PBR_UV1_VERTEX_BUFFER_LAYOUT } from '../../viewer/materials/viewer-pbr-texture-uv1.ts';
import { packTerraViewerNormalOcclusionMaterialPayload } from '../../viewer/materials/viewer-material-uniform-owner.ts';
import { VIEWER_VERTEX_LAYOUT } from '../../viewer/geometry/viewer-vertex-layout.ts';
import { DEPTH_FORMAT, rendererShader, readCompilationError, popErrorScopes, type ErrorScopeStack } from './static-renderer-extension-pipelines.ts';
import { TerraStaticGlbRendererError } from './static-renderer-error.ts';
import { defaultMaterial, MATERIAL_BYTES, packMaterial } from './static-renderer-material-rows.ts';
import { createTerraPatchGiPbrMultiLightSdrShader, createTerraPatchGiPbrMultiLightLinearShader, composeTerraPbrMultiLightShader, MAX_FRAME_DIRECT_LIGHT_BYTES, TERRA_PATCH_GI_PBR_BRIDGE_MAX_LIGHT_BYTES } from '../../gi/patch/patch-gi-pbr-bridge.ts';

export async function createPatchGiLayouts(
  device: GPUDevice,
  layouts: RendererLayouts,
  format: GPUTextureFormat,
  hdr: boolean,
  receiver?: { readonly sceneLayout: GPUBindGroupLayout; readonly giLayout: GPUBindGroupLayout; readonly shader: string },
): Promise<RendererPatchGiLayouts> {
  if (device.limits.maxBindGroups < 4) {
    throw new TerraStaticGlbRendererError('Patch GI PBR raster requires four bind groups');
  }
  if (device.limits.maxStorageBuffersPerShaderStage < 2) {
    throw new TerraStaticGlbRendererError('Patch GI PBR raster requires two fragment-stage storage buffers');
  }
  const outputBindingBytes = 128 * 16;
  if (device.limits.maxStorageBufferBindingSize < outputBindingBytes ||
      device.limits.maxStorageBufferBindingSize < TERRA_PATCH_GI_PBR_BRIDGE_MAX_LIGHT_BYTES) {
    throw new TerraStaticGlbRendererError('Patch GI surface or light packet exceeds maxStorageBufferBindingSize');
  }
  const scopes: ErrorScopeStack = { count: 0 };
  try {
    device.pushErrorScope('out-of-memory');
    scopes.count += 1;
    device.pushErrorScope('validation');
    scopes.count += 1;
    const shader = device.createShaderModule({
      label: 'Terra static PBR one-bounce GI shader',
      code: receiver?.shader ?? (hdr ? createTerraPatchGiPbrMultiLightLinearShader() : createTerraPatchGiPbrMultiLightSdrShader()),
    });
    const bindGroupLayout = receiver?.giLayout ?? device.createBindGroupLayout({
      label: 'Terra static PBR one-bounce GI surface and direct-light layout',
      entries: [
        { binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'read-only-storage', minBindingSize: 16 } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'read-only-storage', minBindingSize: TERRA_PATCH_GI_PBR_BRIDGE_MAX_LIGHT_BYTES } },
      ],
    });
    const pipelineLayout = device.createPipelineLayout({
      label: 'Terra static PBR one-bounce GI pipeline layout',
      bindGroupLayouts: [receiver?.sceneLayout ?? layouts.scene, layouts.material, layouts.model, bindGroupLayout],
    });
    const descriptor: GPURenderPipelineDescriptor = {
      label: 'Terra static OPAQUE PBR one-bounce GI pipeline',
      layout: pipelineLayout,
      vertex: {
        module: shader,
        entryPoint: 'vertexMain',
        buffers: [
          VIEWER_VERTEX_LAYOUT,
          {
            arrayStride: 4,
            stepMode: 'vertex',
            attributes: [{ shaderLocation: 5, offset: 0, format: 'uint32' }],
          },
        ],
      },
      fragment: { module: shader, entryPoint: 'fragmentMain', targets: [{ format }] },
      primitive: { topology: 'triangle-list', frontFace: 'ccw', cullMode: 'back' },
      depthStencil: { format: DEPTH_FORMAT, depthWriteEnabled: true, depthCompare: 'less' },
    };
    const pipeline = device.createRenderPipeline(descriptor);
    const mirroredPipeline = device.createRenderPipeline({
      ...descriptor,
      label: 'Terra static OPAQUE PBR one-bounce GI mirrored pipeline',
      primitive: { topology: 'triangle-list', frontFace: 'cw', cullMode: 'back' },
    });
    const errors = await popErrorScopes(device, scopes);
    const gpuError = errors.find((error) => error !== null);
    if (gpuError) throw new TerraStaticGlbRendererError('Patch GI PBR pipeline GPU error: ' + gpuError.message, { cause: gpuError });
    const compilation = await readCompilationError(shader);
    if (compilation) throw new TerraStaticGlbRendererError('Patch GI PBR shader compilation failed: ' + compilation);
    return { bindGroupLayout, pipelineLayout, shader, pipeline, mirroredPipeline };
  } catch (error) {
    if (scopes.count > 0) await popErrorScopes(device, scopes).catch(() => []);
    throw error instanceof TerraStaticGlbRendererError
      ? error
      : new TerraStaticGlbRendererError('Patch GI PBR pipeline setup failed', { cause: error });
  }
}



export async function createLayouts(device: GPUDevice, format: GPUTextureFormat, normalOcclusion: boolean, uv1: boolean, hdr: boolean, transmissionEnabled: boolean, boundedLighting: boolean): Promise<RendererLayouts> {
  const materialBytes = normalOcclusion ? 224 : MATERIAL_BYTES;
  const baseShader = rendererShader(undefined, hdr ? 'hdr-linear' : 'sdr');
  const shader = device.createShaderModule({ label: 'Terra static GLB PBR shader', code: normalOcclusion ? withTerraViewerNormalOcclusionTextureUv(uv1 ? withTerraViewerPbrTextureUv1(baseShader, { allowBaseColorUv1: true }) : baseShader, { allowTexCoord1: uv1 }) : baseShader });
  const compilation = await readCompilationError(shader);
  if (compilation) throw new TerraStaticGlbRendererError('PBR shader compilation failed: ' + compilation);

  const allocatedBuffers: GPUBuffer[] = [];
  const fallbacks: GPUTexture[] = [];
  const scopes: ErrorScopeStack = { count: 0 };
  try {
  device.pushErrorScope('out-of-memory');
  scopes.count += 1;
  device.pushErrorScope('validation');
  scopes.count += 1;
  const scene = device.createBindGroupLayout({
    label: 'Terra static renderer scene layout',
    entries: [
      { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform', minBindingSize: SCENE_BYTES } },
      { binding: 1, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform', minBindingSize: DIFFUSE_SH_BYTES } },
    ],
  });
  const materialEntries: GPUBindGroupLayoutEntry[] = [
    { binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform', minBindingSize: materialBytes } },
    ...[1, 3, 5, 7, 9].map((binding) => ({ binding, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' as const, viewDimension: '2d' as const } })),
    ...[2, 4, 6, 8, 10].map((binding) => ({ binding, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' as const } })),
  ];
  const material = device.createBindGroupLayout({ label: 'Terra static renderer material layout', entries: materialEntries });
  const model = device.createBindGroupLayout({
    label: 'Terra static renderer model layout',
    entries: [{ binding: 0, visibility: GPUShaderStage.VERTEX | (transmissionEnabled ? GPUShaderStage.FRAGMENT : 0), buffer: { type: 'uniform', minBindingSize: MODEL_BYTES } }],
  });
  const pipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [scene, material, model] });
  const sceneBuffer = device.createBuffer({ label: 'Terra static scene uniforms', size: SCENE_BYTES, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  allocatedBuffers.push(sceneBuffer);
  const shBuffer = device.createBuffer({ label: 'Terra static zero SH uniforms', size: DIFFUSE_SH_BYTES, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  allocatedBuffers.push(shBuffer);
  const zeroSh = new Float32Array(DIFFUSE_SH_BYTES / 4);
  device.queue.writeBuffer(shBuffer, 0, zeroSh.buffer, zeroSh.byteOffset, zeroSh.byteLength);

  const sampler = device.createSampler({ label: 'Terra static fallback sampler', magFilter: 'linear', minFilter: 'linear', mipmapFilter: 'nearest' });
  const fallbackPixels = [
    new Uint8Array([255, 255, 255, 255]), // baseColor and occlusion
    new Uint8Array([255, 255, 255, 255]), // metallic-roughness: G=1, B=1
    new Uint8Array([255, 255, 255, 255]), // emissive
    new Uint8Array([128, 128, 255, 255]), // flat normal
  ];
  for (let i = 0; i < fallbackPixels.length; i += 1) {
    const texture = device.createTexture({
      label: 'Terra static fallback texture ' + i,
      size: [1, 1, 1],
      format: 'rgba8unorm',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    fallbacks.push(texture);
    device.queue.writeTexture({ texture }, fallbackPixels[i]!, { bytesPerRow: 4, rowsPerImage: 1 }, [1, 1, 1]);
  }
  const views = fallbacks.map((texture) => texture.createView());
  const materialGroupForBuffer = (buffer: GPUBuffer): GPUBindGroup => device.createBindGroup({
    label: 'Terra static fallback material bind group',
    layout: material,
    entries: [
      { binding: 0, resource: { buffer, offset: 0, size: materialBytes } },
      { binding: 1, resource: views[0]! }, { binding: 2, resource: sampler },
      { binding: 3, resource: views[1]! }, { binding: 4, resource: sampler },
      { binding: 5, resource: views[2]! }, { binding: 6, resource: sampler },
      { binding: 7, resource: views[3]! }, { binding: 8, resource: sampler },
      { binding: 9, resource: views[0]! }, { binding: 10, resource: sampler },
    ],
  });
  const pipelineDescriptor: GPURenderPipelineDescriptor = {
    label: 'Terra static OPAQUE PBR pipeline',
    layout: pipelineLayout,
    vertex: {
      module: shader,
      entryPoint: 'vertexMain',
      buffers: [VIEWER_VERTEX_LAYOUT, ...(uv1 ? [TERRA_VIEWER_PBR_UV1_VERTEX_BUFFER_LAYOUT] : [])],
    },
    fragment: { module: shader, entryPoint: 'fragmentMain', targets: [{ format }] },
    primitive: { topology: 'triangle-list', frontFace: 'ccw', cullMode: 'back' },
    depthStencil: { format: DEPTH_FORMAT, depthWriteEnabled: true, depthCompare: 'less' },
  };
  const pipeline = device.createRenderPipeline(pipelineDescriptor);
  const mirroredPipeline = device.createRenderPipeline({
    ...pipelineDescriptor,
    label: 'Terra static OPAQUE PBR mirrored pipeline',
    primitive: { topology: 'triangle-list', frontFace: 'cw', cullMode: 'back' },
  });
  const doubleSidedPipeline = device.createRenderPipeline({
    ...pipelineDescriptor,
    label: 'Terra static double-sided PBR pipeline',
    primitive: { topology: 'triangle-list', frontFace: 'ccw', cullMode: 'none' },
  });
  const doubleSidedMirroredPipeline = device.createRenderPipeline({
    ...pipelineDescriptor,
    label: 'Terra static double-sided PBR mirrored pipeline',
    primitive: { topology: 'triangle-list', frontFace: 'cw', cullMode: 'none' },
  });
  let transmission: RendererLayouts['transmission'];
  if (transmissionEnabled) {
    const glassMaterial = device.createBindGroupLayout({
      label: 'Terra static transmission material layout',
      entries: [...materialEntries, ...staticRendererTransmissionMaterialLayoutEntries()],
    });
    const background = device.createBindGroupLayout({
      label: 'Terra static transmission background layout',
      entries: staticRendererTransmissionBackgroundLayoutEntries(),
    });
    const glassPipelines = (code: string, backgroundLayout: GPUBindGroupLayout, label: string) => {
      const module = device.createShaderModule({ label, code });
      const layout = device.createPipelineLayout({ bindGroupLayouts: [scene, glassMaterial, model, backgroundLayout] });
      return (['back', 'none'] as const).flatMap(cullMode =>
        (['ccw', 'cw'] as const).map(frontFace => device.createRenderPipeline({
          ...pipelineDescriptor,
          label,
          layout,
          vertex: { ...pipelineDescriptor.vertex, module },
          fragment: { module, entryPoint: 'fragmentMain', targets: [{ format }] },
          primitive: { topology: 'triangle-list', frontFace, cullMode },
        })));
    };
    let bounded: NonNullable<RendererLayouts['transmission']>['bounded'];
    if (boundedLighting) {
      const background = device.createBindGroupLayout({
        label: 'Terra bounded transmission background and light packet',
        entries: [
          { binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'read-only-storage', minBindingSize: TERRA_PATCH_GI_PBR_BRIDGE_MAX_LIGHT_BYTES } },
          ...staticRendererTransmissionBackgroundLayoutEntries().map(entry => ({ ...entry, binding: entry.binding + 1 })),
        ],
      });
      const code = composeTerraViewerBoundedTransmissionShader(composeTerraPbrMultiLightShader(baseShader, 0), 1, 2);
      bounded = { background, pipelines: glassPipelines(code, background, 'Terra static bounded transmission pipeline') };
    }
    transmission = {
      material: glassMaterial, background, bounded,
      pipelines: glassPipelines(rendererShader(terraViewerTransmissionShader, 'hdr-linear'), background, 'Terra static transmission pipeline'),
    };
  }
  const defaultMaterialBuffer = device.createBuffer({ label: 'Terra default material uniform', size: materialBytes, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  allocatedBuffers.push(defaultMaterialBuffer);
  const defaultBaseMaterial = packMaterial(defaultMaterial());
  const defaultMaterialData = normalOcclusion ? packTerraViewerNormalOcclusionMaterialPayload(defaultBaseMaterial, packViewerNormalOcclusionUvRows({})) : defaultBaseMaterial;
  device.queue.writeBuffer(defaultMaterialBuffer, 0, defaultMaterialData.buffer, defaultMaterialData.byteOffset, defaultMaterialData.byteLength);
  const defaultMaterialGroup = materialGroupForBuffer(defaultMaterialBuffer);
  const sceneGroup = device.createBindGroup({
    label: 'Terra static scene bind group',
    layout: scene,
    entries: [
      { binding: 0, resource: { buffer: sceneBuffer, offset: 0, size: SCENE_BYTES } },
      { binding: 1, resource: { buffer: shBuffer, offset: 0, size: DIFFUSE_SH_BYTES } },
    ],
  });
  const deferredErrors = await popErrorScopes(device, scopes);
  const deferred = deferredErrors.find((error) => error !== null);
  if (deferred) throw new TerraStaticGlbRendererError('Renderer GPU initialization failed: ' + deferred.message);
  return {
    scene, material, model, pipelineLayout, sceneBuffer, shBuffer, sceneGroup, shader, pipeline, mirroredPipeline,
    doubleSidedPipeline, doubleSidedMirroredPipeline, sampler,
    transmission,
    fallbacks,
    defaultMaterialGroup,
    defaultMaterialBuffer,
  };
  } catch (error) {
    if (scopes.count > 0) {
      await popErrorScopes(device, scopes).catch(() => []);
    }
    for (const buffer of allocatedBuffers) { try { buffer.destroy(); } catch { /* Device may be lost. */ } }
    for (const texture of fallbacks) { try { texture.destroy(); } catch { /* Device may be lost. */ } }
    throw error instanceof TerraStaticGlbRendererError ? error : new TerraStaticGlbRendererError('Renderer GPU initialization failed', { cause: error });
  }
}

/** UV0-only LOD variants reuse the direct scene/material/model and optional light layouts. */
export async function createUv0LodPipelines(
  device: GPUDevice, layouts: RendererLayouts, format: GPUTextureFormat, hdr: boolean, bounded: boolean,
): Promise<Pick<RendererLayouts, 'pipeline' | 'mirroredPipeline' | 'doubleSidedPipeline' | 'doubleSidedMirroredPipeline'>> {
  const lightLayout = bounded ? layouts.directLighting?.lightLayout : undefined;
  if (bounded && !lightLayout) throw new TerraStaticGlbRendererError('Bounded LOD light layout is unavailable');
  const scopes: ErrorScopeStack = { count: 0 };
  try {
    device.pushErrorScope('out-of-memory'); scopes.count++;
    device.pushErrorScope('validation'); scopes.count++;
    const base = withTerraViewerNormalOcclusionTextureUv(rendererShader(undefined, hdr ? 'hdr-linear' : 'sdr'));
    const shader = device.createShaderModule({ label: 'Terra UV0 LOD PBR shader',
      code: bounded ? composeTerraPbrMultiLightShader(base, 0) : base });
    const layout = device.createPipelineLayout({ bindGroupLayouts: [layouts.scene, layouts.material, layouts.model, ...(lightLayout ? [lightLayout] : [])] });
    const descriptor: GPURenderPipelineDescriptor = {
      label: 'Terra UV0 LOD PBR pipeline', layout,
      vertex: { module: shader, entryPoint: 'vertexMain', buffers: [VIEWER_VERTEX_LAYOUT] },
      fragment: { module: shader, entryPoint: 'fragmentMain', targets: [{ format }] },
      primitive: { topology: 'triangle-list', frontFace: 'ccw', cullMode: 'back' },
      depthStencil: { format: DEPTH_FORMAT, depthWriteEnabled: true, depthCompare: 'less' },
    };
    const pipeline = device.createRenderPipeline(descriptor);
    const mirroredPipeline = device.createRenderPipeline({ ...descriptor, primitive: { topology: 'triangle-list', frontFace: 'cw', cullMode: 'back' } });
    const doubleSidedPipeline = device.createRenderPipeline({ ...descriptor, primitive: { topology: 'triangle-list', frontFace: 'ccw', cullMode: 'none' } });
    const doubleSidedMirroredPipeline = device.createRenderPipeline({ ...descriptor, primitive: { topology: 'triangle-list', frontFace: 'cw', cullMode: 'none' } });
    const errors = await popErrorScopes(device, scopes);
    const error = errors.find(value => value !== null);
    if (error) throw new TerraStaticGlbRendererError('UV0 LOD pipeline setup failed: ' + error.message);
    const compilation = await readCompilationError(shader);
    if (compilation) throw new TerraStaticGlbRendererError('UV0 LOD shader compilation failed: ' + compilation);
    return { pipeline, mirroredPipeline, doubleSidedPipeline, doubleSidedMirroredPipeline };
  } catch (error) {
    if (scopes.count > 0) await popErrorScopes(device, scopes).catch(() => []);
    throw error;
  }
}

export async function createDirectLightingPipeline(
  device: GPUDevice,
  layouts: RendererLayouts,
  format: GPUTextureFormat,
  normalOcclusion: boolean,
  uv1: boolean,
  hdr: boolean,
): Promise<NonNullable<RendererLayouts['directLighting']>> {
  if (device.limits.maxBindGroups < 4 || device.limits.maxStorageBuffersPerShaderStage < 1 ||
      device.limits.maxStorageBufferBindingSize < TERRA_PATCH_GI_PBR_BRIDGE_MAX_LIGHT_BYTES ||
      device.limits.maxBufferSize < TERRA_PATCH_GI_PBR_BRIDGE_MAX_LIGHT_BYTES) {
    throw new TerraStaticGlbRendererError('Configurable direct lights require four bind groups and a 400-byte fragment storage buffer');
  }
  const scopes: ErrorScopeStack = { count: 0 };
  let buffer: GPUBuffer | undefined;
  try {
    device.pushErrorScope('out-of-memory'); scopes.count += 1;
    device.pushErrorScope('validation'); scopes.count += 1;
    const baseShader = rendererShader(undefined, hdr ? 'hdr-linear' : 'sdr');
    const shader = device.createShaderModule({
      label: 'Terra static bounded direct-light shader',
      code: composeTerraPbrMultiLightShader(normalOcclusion ? withTerraViewerNormalOcclusionTextureUv(uv1 ? withTerraViewerPbrTextureUv1(baseShader, { allowBaseColorUv1: true }) : baseShader, { allowTexCoord1: uv1 }) : baseShader, 0),
    });
    const lightLayout = device.createBindGroupLayout({
      label: 'Terra static bounded direct-light layout',
      entries: [{ binding: 0, visibility: GPUShaderStage.FRAGMENT,
        buffer: { type: 'read-only-storage', minBindingSize: TERRA_PATCH_GI_PBR_BRIDGE_MAX_LIGHT_BYTES } }],
    });
    const pipelineLayout = device.createPipelineLayout({
      bindGroupLayouts: [layouts.scene, layouts.material, layouts.model, lightLayout],
    });
    const bindingBytes = Math.floor(Math.min(MAX_FRAME_DIRECT_LIGHT_BYTES, device.limits.maxStorageBufferBindingSize,
      device.limits.maxBufferSize) / 16) * 16;
    buffer = device.createBuffer({
      label: 'Terra static bounded direct-light packet',
      size: bindingBytes,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    const group = device.createBindGroup({
      layout: lightLayout,
      entries: [{ binding: 0, resource: { buffer, offset: 0, size: bindingBytes } }],
    });
    const descriptor: GPURenderPipelineDescriptor = {
      label: 'Terra static bounded direct-light pipeline',
      layout: pipelineLayout,
      vertex: { module: shader, entryPoint: 'vertexMain', buffers: [VIEWER_VERTEX_LAYOUT, ...(uv1 ? [TERRA_VIEWER_PBR_UV1_VERTEX_BUFFER_LAYOUT] : [])] },
      fragment: { module: shader, entryPoint: 'fragmentMain', targets: [{ format }] },
      primitive: { topology: 'triangle-list', frontFace: 'ccw', cullMode: 'back' },
      depthStencil: { format: DEPTH_FORMAT, depthWriteEnabled: true, depthCompare: 'less' },
    };
    const pipeline = device.createRenderPipeline(descriptor);
    const mirroredPipeline = device.createRenderPipeline({
      ...descriptor,
      label: 'Terra static bounded direct-light mirrored pipeline',
      primitive: { topology: 'triangle-list', frontFace: 'cw', cullMode: 'back' },
    });
    const doubleSidedPipeline = device.createRenderPipeline({
      ...descriptor, label: 'Terra static bounded double-sided direct-light pipeline',
      primitive: { topology: 'triangle-list', frontFace: 'ccw', cullMode: 'none' },
    });
    const doubleSidedMirroredPipeline = device.createRenderPipeline({
      ...descriptor, label: 'Terra static bounded double-sided direct-light mirrored pipeline',
      primitive: { topology: 'triangle-list', frontFace: 'cw', cullMode: 'none' },
    });
    const errors = await popErrorScopes(device, scopes);
    const gpuError = errors.find(error => error !== null);
    if (gpuError) throw new TerraStaticGlbRendererError('Direct-light pipeline GPU error: ' + gpuError.message);
    const compilation = await readCompilationError(shader);
    if (compilation) throw new TerraStaticGlbRendererError('Direct-light shader compilation failed: ' + compilation);
    return { buffer, group, lightLayout, pipeline, mirroredPipeline, doubleSidedPipeline, doubleSidedMirroredPipeline };
  } catch (error) {
    if (scopes.count > 0) await popErrorScopes(device, scopes).catch(() => []);
    try { buffer?.destroy(); } catch { /* Device may already be lost. */ }
    throw error instanceof TerraStaticGlbRendererError ? error :
      new TerraStaticGlbRendererError('Direct-light pipeline setup failed', { cause: error });
  }
}

export function destroyLayouts(layouts: RendererLayouts): void {
  layouts.sheen?.dispose();
  layouts.layered?.dispose();
  for (const texture of layouts.fallbacks) {
    try { texture.destroy(); } catch { /* Device may already be lost. */ }
  }
  for (const buffer of [layouts.sceneBuffer, layouts.shBuffer, layouts.defaultMaterialBuffer, layouts.directLighting?.buffer]) {
    if (!buffer) continue;
    try { buffer.destroy(); } catch { /* Device may already be lost. */ }
  }
}
