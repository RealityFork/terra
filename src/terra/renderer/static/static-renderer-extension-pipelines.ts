import { VIEWER_VERTEX_LAYOUT } from '../../viewer/geometry/viewer-vertex-layout.ts';
import { terraViewerShader } from '../../viewer/materials/viewer-shader.ts';
import {
  composeTerraViewerIorClearcoatShader,
  composeTerraViewerTexturedIorClearcoatShader,
  TERRA_VIEWER_IOR_CLEARCOAT_ABI_BYTES,
  TERRA_VIEWER_TEXTURED_IOR_CLEARCOAT_ABI_BYTES,
  TERRA_VIEWER_TEXTURED_IOR_CLEARCOAT_BINDINGS,
} from '../../viewer/materials/viewer-ior-clearcoat-pbr.ts';
import {
  composeTerraViewerIorSpecularShader,
  composeTerraViewerTexturedIorSpecularShader,
  TERRA_VIEWER_IOR_SPECULAR_PBR_ABI_BYTES,
  TERRA_VIEWER_TEXTURED_IOR_SPECULAR_ABI_BYTES,
  TERRA_VIEWER_TEXTURED_IOR_SPECULAR_BINDINGS,
} from '../../viewer/materials/viewer-ior-specular-pbr.ts';
import { composeTerraViewerIorSpecularClearcoatShader } from '../../viewer/materials/viewer-ior-specular-clearcoat-pbr.ts';
import { composeTerraPbrMultiLightShader } from '../../gi/patch/patch-gi-pbr-bridge.ts';
import { TerraStaticGlbRendererError } from './static-renderer-error.ts';
import { withStaticCameraCutout } from './static-renderer-camera-cutout.ts';

export { VIEWER_VERTEX_STRIDE_BYTES as VERTEX_STRIDE } from '../../viewer/geometry/viewer-vertex-layout.ts';
export const DEPTH_FORMAT: GPUTextureFormat = 'depth24plus';

export interface StaticMaterialPipelineSet extends StaticExtensionPipelineVariants {
  readonly material: GPUBindGroupLayout;
  readonly pipelineLayout: GPUPipelineLayout;
}

export interface StaticExtensionPipelineVariants {
  readonly pipeline: GPURenderPipeline;
  readonly mirroredPipeline: GPURenderPipeline;
  readonly doubleSidedPipeline?: GPURenderPipeline;
  readonly doubleSidedMirroredPipeline?: GPURenderPipeline;
}

function createDoubleSidedVariants(device: GPUDevice, descriptor: GPURenderPipelineDescriptor) {
  return {
    doubleSidedPipeline: device.createRenderPipeline({
      ...descriptor, label: descriptor.label + ' double-sided',
      primitive: { topology: 'triangle-list', frontFace: 'ccw', cullMode: 'none' },
    }),
    doubleSidedMirroredPipeline: device.createRenderPipeline({
      ...descriptor, label: descriptor.label + ' double-sided mirrored',
      primitive: { topology: 'triangle-list', frontFace: 'cw', cullMode: 'none' },
    }),
  };
}

/** Borrowed layouts and pipelines; callers own any buffers attached to them. */
export interface StaticExtensionPipelineInputs {
  readonly scene: GPUBindGroupLayout;
  readonly model: GPUBindGroupLayout;
  readonly directLighting?: { readonly lightLayout: GPUBindGroupLayout };
  readonly iorClearcoat?: StaticMaterialPipelineSet;
  readonly iorSpecular?: StaticMaterialPipelineSet;
  readonly iorSpecularClearcoat?: StaticMaterialPipelineSet;
}

export function rendererShader(baseShader = terraViewerShader, output: 'sdr' | 'hdr-linear' = 'sdr'): string {
  const earlyFlip = '  if (material.factors.z > 0.5 && !frontFacing) {\n    normal = -normal;\n  }\n';
  const lightingMarker = '  let toLight = scene.lightPositionRange.xyz - input.worldPosition;';
  if (baseShader.split(earlyFlip).length !== 2 || baseShader.split(lightingMarker).length !== 2) {
    throw new TerraStaticGlbRendererError('PBR shader double-sided normal seam is missing or ambiguous');
  }
  let source = withStaticCameraCutout(baseShader).replace(earlyFlip, '').replace(lightingMarker, earlyFlip + lightingMarker)
    .replace('@builtin(position) clipPosition:', '@invariant @builtin(position) clipPosition:');
  if (!source.includes('@invariant @builtin(position) clipPosition:')) {
    throw new TerraStaticGlbRendererError('PBR shader position invariant seam is missing');
  }
  if (output === 'hdr-linear') {
    if (!source.includes('return vec4<f32>(linearColor, outputAlpha);')) {
      throw new TerraStaticGlbRendererError('PBR shader no longer matches the renderer color-output seam');
    }
    return source;
  }
  source = source.replace(
    'struct SceneUniforms {',
    `fn terraStaticLinearToSrgb(value: vec3<f32>) -> vec3<f32> {
  let c = clamp(value, vec3<f32>(0.0), vec3<f32>(1.0));
  let low = 12.92 * c;
  let high = 1.055 * pow(c, vec3<f32>(1.0 / 2.4)) - vec3<f32>(0.055);
  return select(high, low, c <= vec3<f32>(0.0031308));
}
struct SceneUniforms {`,
  );
  source = source.replace(
    'return vec4<f32>(linearColor, outputAlpha);',
    'return vec4<f32>(terraStaticLinearToSrgb(linearColor), outputAlpha);',
  );
  if (!source.includes('terraStaticLinearToSrgb(linearColor)')) {
    throw new TerraStaticGlbRendererError('PBR shader no longer matches the renderer color-output seam');
  }
  return source;
}

export async function readCompilationError(shader: GPUShaderModule): Promise<string | undefined> {
  if (typeof shader.getCompilationInfo !== 'function') return undefined;
  const info = await shader.getCompilationInfo();
  const errors = info.messages.filter((message) => message.type === 'error');
  return errors.length > 0 ? errors.map((message) => message.message).join('\n') : undefined;
}

export interface ErrorScopeStack { count: number; }

export function popErrorScopes(device: GPUDevice, scopes: ErrorScopeStack): Promise<(GPUError | null)[]> {
  // A pop consumes the top scope synchronously. Decrement before invoking it so a
  // synchronous throw cannot make rollback pop a caller-owned scope a second time.
  const pending: Promise<GPUError | null>[] = [];
  let synchronousError: unknown;
  while (scopes.count > 0) {
    scopes.count -= 1;
    try {
      pending.push(device.popErrorScope());
    } catch (error) {
      synchronousError ??= error;
    }
  }
  return Promise.all(pending).then((results) => {
    if (synchronousError !== undefined) throw synchronousError;
    return results;
  });
}

export interface StaticRendererDirectPipelineLayouts {
  readonly scene: GPUBindGroupLayout;
  readonly model: GPUBindGroupLayout;
  readonly lightLayout?: GPUBindGroupLayout;
}

export interface StaticRendererDirectPipelines extends StaticExtensionPipelineVariants {
  readonly material: GPUBindGroupLayout;
  readonly bounded?: StaticExtensionPipelineVariants;
}

export async function createStaticRendererDirectPipelines(
  device: GPUDevice,
  layouts: StaticRendererDirectPipelineLayouts,
  format: GPUTextureFormat,
  hdrLinear: boolean,
  plan: {
    readonly variant: string;
    readonly materialBytes: number;
    readonly textureSlots: readonly { readonly texture: number; readonly sampler: number }[];
    readonly additionalMaterialEntries?: readonly GPUBindGroupLayoutEntry[];
    readonly compose: (hdrLinear: boolean, bounded: boolean) => string;
  },
): Promise<StaticRendererDirectPipelines> {
  const { variant, materialBytes, textureSlots } = plan;
  if (hdrLinear && format !== 'rgba16float') {
    throw new TerraStaticGlbRendererError('HDR ' + variant + ' pipeline requires rgba16float');
  }
  const scopes: ErrorScopeStack = { count: 0 };
  try {
    device.pushErrorScope('out-of-memory'); scopes.count += 1;
    device.pushErrorScope('validation'); scopes.count += 1;
    const visibility = GPUShaderStage.FRAGMENT;
    const material = device.createBindGroupLayout({
      label: 'Terra static ' + variant + ' material layout',
      entries: [
        { binding: 0, visibility, buffer: { type: 'uniform', minBindingSize: materialBytes } },
        ...[1, 3, 5, 7, 9, ...textureSlots.map(slot => slot.texture)].map(binding => ({
          binding, visibility, texture: { sampleType: 'float' as const },
        })),
        ...[2, 4, 6, 8, 10, ...textureSlots.map(slot => slot.sampler)].map(binding => ({
          binding, visibility, sampler: { type: 'filtering' as const },
        })),
        ...(plan.additionalMaterialEntries ?? []),
      ],
    });
    const createPair = (lightLayout?: GPUBindGroupLayout) => {
      const label = 'Terra static ' + (lightLayout ? 'bounded ' : '') + variant;
      const shader = device.createShaderModule({ label, code: plan.compose(hdrLinear, lightLayout !== undefined) });
      const bindGroupLayouts = [layouts.scene, material, layouts.model];
      if (lightLayout) bindGroupLayouts.push(lightLayout);
      const layout = device.createPipelineLayout({ label, bindGroupLayouts });
      const descriptor: GPURenderPipelineDescriptor = {
        label, layout,
        vertex: { module: shader, entryPoint: 'vertexMain', buffers: [VIEWER_VERTEX_LAYOUT] },
        fragment: { module: shader, entryPoint: 'fragmentMain', targets: [{ format }] },
        primitive: { topology: 'triangle-list', frontFace: 'ccw', cullMode: 'back' },
        depthStencil: { format: DEPTH_FORMAT, depthWriteEnabled: true, depthCompare: 'less' },
      };
      const pipeline = device.createRenderPipeline(descriptor);
      const mirroredPipeline = device.createRenderPipeline({
        ...descriptor,
        label: label + ' mirrored',
        primitive: { topology: 'triangle-list', frontFace: 'cw', cullMode: 'back' },
      });
      return { shader, pipelines: { pipeline, mirroredPipeline } };
    };
    const legacy = createPair();
    const bounded = layouts.lightLayout ? createPair(layouts.lightLayout) : undefined;
    const errors = popErrorScopes(device, scopes);
    const [gpuErrors, legacyCompilation, boundedCompilation] = await Promise.all([
      errors, readCompilationError(legacy.shader), bounded && readCompilationError(bounded.shader),
    ]);
    const failure = legacyCompilation ?? boundedCompilation ?? gpuErrors.find(error => error !== null)?.message;
    if (failure) throw new TerraStaticGlbRendererError('Static ' + variant + ' pipeline setup failed: ' + failure);
    return { material, ...legacy.pipelines, bounded: bounded?.pipelines };
  } catch (error) {
    if (scopes.count > 0) await popErrorScopes(device, scopes).catch(() => []);
    throw error instanceof TerraStaticGlbRendererError ? error :
      new TerraStaticGlbRendererError('Static ' + variant + ' pipeline setup failed', { cause: error });
  }
}

const extensionShaders = {
  'ior-clearcoat': composeTerraViewerIorClearcoatShader,
  'ior-clearcoat-textured': composeTerraViewerTexturedIorClearcoatShader,
  'ior-specular': composeTerraViewerIorSpecularShader,
  'ior-specular-textured': composeTerraViewerTexturedIorSpecularShader,
  'ior-specular-clearcoat': composeTerraViewerIorSpecularClearcoatShader,
};

export async function createBoundedExtensionPipeline(
  device: GPUDevice,
  layouts: StaticExtensionPipelineInputs,
  format: GPUTextureFormat,
  variant: 'ior-clearcoat' | 'ior-specular' | 'ior-specular-clearcoat',
  hdrLinear = false,
  texturedClearcoat = false,
  texturedSpecular = false,
): Promise<StaticExtensionPipelineVariants> {
  if (hdrLinear && format !== 'rgba16float') throw new TerraStaticGlbRendererError('HDR extension pipeline requires rgba16float');
  const direct = layouts.directLighting;
  const extension = variant === 'ior-clearcoat' ? layouts.iorClearcoat :
    variant === 'ior-specular' ? layouts.iorSpecular : layouts.iorSpecularClearcoat;
  if (!direct || !extension) throw new TerraStaticGlbRendererError('Bounded extension pipeline prerequisites are missing');
  const shaderVariant = variant === 'ior-clearcoat' && texturedClearcoat ? 'ior-clearcoat-textured' :
    variant === 'ior-specular' && texturedSpecular ? 'ior-specular-textured' : variant;
  const source = extensionShaders[shaderVariant]();
  const scopes: ErrorScopeStack = { count: 0 };
  try {
    device.pushErrorScope('out-of-memory'); scopes.count += 1;
    device.pushErrorScope('validation'); scopes.count += 1;
    const shader = device.createShaderModule({
      label: 'Terra static bounded ' + shaderVariant + ' shader',
      code: composeTerraPbrMultiLightShader(rendererShader(source, hdrLinear ? 'hdr-linear' : 'sdr'), 0, shaderVariant),
    });
    const pipelineLayout = device.createPipelineLayout({
      bindGroupLayouts: [layouts.scene, extension.material, layouts.model, direct.lightLayout],
    });
    const descriptor: GPURenderPipelineDescriptor = {
      label: 'Terra static bounded ' + shaderVariant + ' pipeline',
      layout: pipelineLayout,
      vertex: { module: shader, entryPoint: 'vertexMain', buffers: [VIEWER_VERTEX_LAYOUT] },
      fragment: { module: shader, entryPoint: 'fragmentMain', targets: [{ format }] },
      primitive: { topology: 'triangle-list', frontFace: 'ccw', cullMode: 'back' },
      depthStencil: { format: DEPTH_FORMAT, depthWriteEnabled: true, depthCompare: 'less' },
    };
    const pipeline = device.createRenderPipeline(descriptor);
    const mirroredPipeline = device.createRenderPipeline({
      ...descriptor, label: 'Terra static bounded ' + shaderVariant + ' mirrored pipeline',
      primitive: { topology: 'triangle-list', frontFace: 'cw', cullMode: 'back' },
    });
    const doubleSided = shaderVariant === 'ior-specular-textured' ? createDoubleSidedVariants(device, descriptor) : undefined;
    const errors = await popErrorScopes(device, scopes);
    const gpuError = errors.find(error => error !== null);
    if (gpuError) throw new TerraStaticGlbRendererError('Bounded extension pipeline GPU error: ' + gpuError.message);
    const compilation = await readCompilationError(shader);
    if (compilation) throw new TerraStaticGlbRendererError('Bounded extension shader compilation failed: ' + compilation);
    return { pipeline, mirroredPipeline, ...doubleSided };
  } catch (error) {
    if (scopes.count > 0) await popErrorScopes(device, scopes).catch(() => []);
    throw error instanceof TerraStaticGlbRendererError ? error :
      new TerraStaticGlbRendererError('Bounded extension pipeline setup failed', { cause: error });
  }
}

export async function createIorClearcoatPipeline(
  device: GPUDevice,
  layouts: StaticExtensionPipelineInputs,
  format: GPUTextureFormat,
  hdrLinear = false,
): Promise<StaticMaterialPipelineSet> {
  return createClearcoatPipeline(device, layouts, format, hdrLinear, false);
}

export async function createTexturedIorClearcoatPipeline(
  device: GPUDevice,
  layouts: StaticExtensionPipelineInputs,
  format: GPUTextureFormat,
  hdrLinear = false,
): Promise<StaticMaterialPipelineSet> {
  return createClearcoatPipeline(device, layouts, format, hdrLinear, true);
}

async function createClearcoatPipeline(
  device: GPUDevice,
  layouts: StaticExtensionPipelineInputs,
  format: GPUTextureFormat,
  hdrLinear: boolean,
  textured: boolean,
): Promise<StaticMaterialPipelineSet> {
  if (hdrLinear && format !== 'rgba16float') throw new TerraStaticGlbRendererError('HDR extension pipeline requires rgba16float');
  if (device.limits.maxBindGroups < 3) throw new TerraStaticGlbRendererError('IOR+clearcoat direct path requires three bind groups');
  const slots = textured ? Object.values(TERRA_VIEWER_TEXTURED_IOR_CLEARCOAT_BINDINGS) : [];
  const byteLength = textured ? TERRA_VIEWER_TEXTURED_IOR_CLEARCOAT_ABI_BYTES : TERRA_VIEWER_IOR_CLEARCOAT_ABI_BYTES;
  const label = textured ? 'IOR + textured clearcoat' : 'IOR + clearcoat';
  const scopes: ErrorScopeStack = { count: 0 };
  try {
    device.pushErrorScope('out-of-memory'); scopes.count += 1;
    device.pushErrorScope('validation'); scopes.count += 1;
    const source = textured ? composeTerraViewerTexturedIorClearcoatShader() : composeTerraViewerIorClearcoatShader();
    const shader = device.createShaderModule({
      label: 'Terra static ' + label + ' PBR shader (' + byteLength + '-byte material)',
      code: rendererShader(source, hdrLinear ? 'hdr-linear' : 'sdr'),
    });
    const material = device.createBindGroupLayout({
      label: 'Terra static ' + label + ' material layout (' + byteLength + ' bytes)',
      entries: [
        { binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform', minBindingSize: byteLength } },
        ...[1, 3, 5, 7, 9, ...slots.map(slot => slot.texture)].map((binding) => ({
          binding, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' as const, viewDimension: '2d' as const },
        })),
        ...[2, 4, 6, 8, 10, ...slots.map(slot => slot.sampler)].map((binding) => ({
          binding, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' as const },
        })),
      ],
    });
    const pipelineLayout = device.createPipelineLayout({
      label: 'Terra static ' + label + ' pipeline layout',
      bindGroupLayouts: [layouts.scene, material, layouts.model],
    });
    const descriptor: GPURenderPipelineDescriptor = {
      label: 'Terra static OPAQUE ' + label + ' direct pipeline', layout: pipelineLayout,
      vertex: { module: shader, entryPoint: 'vertexMain', buffers: [VIEWER_VERTEX_LAYOUT] },
      fragment: { module: shader, entryPoint: 'fragmentMain', targets: [{ format }] },
      primitive: { topology: 'triangle-list', frontFace: 'ccw', cullMode: 'back' },
      depthStencil: { format: DEPTH_FORMAT, depthWriteEnabled: true, depthCompare: 'less' },
    };
    const pipeline = device.createRenderPipeline(descriptor);
    const mirroredPipeline = device.createRenderPipeline({
      ...descriptor,
      label: 'Terra static OPAQUE ' + label + ' direct mirrored pipeline',
      primitive: { topology: 'triangle-list', frontFace: 'cw', cullMode: 'back' },
    });
    const compilation = await readCompilationError(shader);
    if (compilation) throw new TerraStaticGlbRendererError('IOR + clearcoat shader compilation failed: ' + compilation);
    const errors = await popErrorScopes(device, scopes);
    const deferred = errors.find((error) => error !== null);
    if (deferred) throw new TerraStaticGlbRendererError('IOR + clearcoat pipeline setup failed: ' + deferred.message);
    return { material, pipelineLayout, pipeline, mirroredPipeline };
  } catch (error) {
    if (scopes.count > 0) await popErrorScopes(device, scopes).catch(() => []);
    throw error instanceof TerraStaticGlbRendererError ? error : new TerraStaticGlbRendererError('IOR + clearcoat pipeline setup failed', { cause: error });
  }
}

export async function createIorSpecularPipeline(
  device: GPUDevice,
  layouts: StaticExtensionPipelineInputs,
  format: GPUTextureFormat,
  hdrLinear = false,
): Promise<StaticMaterialPipelineSet> {
  return createSpecularPipeline(device, layouts, format, hdrLinear, false);
}

export async function createTexturedIorSpecularPipeline(
  device: GPUDevice,
  layouts: StaticExtensionPipelineInputs,
  format: GPUTextureFormat,
  hdrLinear = false,
): Promise<StaticMaterialPipelineSet> {
  return createSpecularPipeline(device, layouts, format, hdrLinear, true);
}

async function createSpecularPipeline(
  device: GPUDevice,
  layouts: StaticExtensionPipelineInputs,
  format: GPUTextureFormat,
  hdrLinear: boolean,
  textured: boolean,
): Promise<StaticMaterialPipelineSet> {
  if (hdrLinear && format !== 'rgba16float') throw new TerraStaticGlbRendererError('HDR extension pipeline requires rgba16float');
  if (device.limits.maxBindGroups < 3) throw new TerraStaticGlbRendererError('IOR+specular direct path requires three bind groups');
  const slots = textured ? Object.values(TERRA_VIEWER_TEXTURED_IOR_SPECULAR_BINDINGS) : [];
  const byteLength = textured ? TERRA_VIEWER_TEXTURED_IOR_SPECULAR_ABI_BYTES : TERRA_VIEWER_IOR_SPECULAR_PBR_ABI_BYTES;
  const label = textured ? 'IOR + textured specular' : 'IOR + specular';
  const scopes: ErrorScopeStack = { count: 0 };
  try {
    device.pushErrorScope('out-of-memory'); scopes.count += 1;
    device.pushErrorScope('validation'); scopes.count += 1;
    const source = textured ? composeTerraViewerTexturedIorSpecularShader() : composeTerraViewerIorSpecularShader();
    const shader = device.createShaderModule({
      label: 'Terra static ' + label + ' PBR shader (' + byteLength + '-byte material)',
      code: rendererShader(source, hdrLinear ? 'hdr-linear' : 'sdr'),
    });
    const material = device.createBindGroupLayout({
      label: 'Terra static ' + label + ' material layout (' + byteLength + ' bytes)',
      entries: [
        { binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform', minBindingSize: byteLength } },
        ...[1, 3, 5, 7, 9, ...slots.map(slot => slot.texture)].map((binding) => ({
          binding, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' as const, viewDimension: '2d' as const },
        })),
        ...[2, 4, 6, 8, 10, ...slots.map(slot => slot.sampler)].map((binding) => ({
          binding, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' as const },
        })),
      ],
    });
    const pipelineLayout = device.createPipelineLayout({
      label: 'Terra static ' + label + ' pipeline layout',
      bindGroupLayouts: [layouts.scene, material, layouts.model],
    });
    const descriptor: GPURenderPipelineDescriptor = {
      label: 'Terra static OPAQUE ' + label + ' direct pipeline',
      layout: pipelineLayout,
      vertex: {
        module: shader,
        entryPoint: 'vertexMain',
        buffers: [VIEWER_VERTEX_LAYOUT],
      },
      fragment: { module: shader, entryPoint: 'fragmentMain', targets: [{ format }] },
      primitive: { topology: 'triangle-list', frontFace: 'ccw', cullMode: 'back' },
      depthStencil: { format: DEPTH_FORMAT, depthWriteEnabled: true, depthCompare: 'less' },
    };
    const pipeline = device.createRenderPipeline(descriptor);
    const mirroredPipeline = device.createRenderPipeline({
      ...descriptor,
      label: 'Terra static OPAQUE ' + label + ' direct mirrored pipeline',
      primitive: { topology: 'triangle-list', frontFace: 'cw', cullMode: 'back' },
    });
    const doubleSided = textured ? createDoubleSidedVariants(device, descriptor) : undefined;
    const scopeErrors = popErrorScopes(device, scopes);
    const [errors, compilation] = await Promise.all([scopeErrors, readCompilationError(shader)]);
    if (compilation) throw new TerraStaticGlbRendererError(label + ' shader compilation failed: ' + compilation);
    const deferred = errors.find((error) => error !== null);
    if (deferred) throw new TerraStaticGlbRendererError(label + ' pipeline setup failed: ' + deferred.message);
    return { material, pipelineLayout, pipeline, mirroredPipeline, ...doubleSided };
  } catch (error) {
    if (scopes.count > 0) await popErrorScopes(device, scopes).catch(() => []);
    throw error instanceof TerraStaticGlbRendererError ? error : new TerraStaticGlbRendererError(label + ' pipeline setup failed', { cause: error });
  }
}

export async function createIorSpecularClearcoatPipeline(
  device: GPUDevice,
  layouts: StaticExtensionPipelineInputs,
  format: GPUTextureFormat,
  hdrLinear = false,
): Promise<StaticMaterialPipelineSet> {
  if (hdrLinear && format !== 'rgba16float') throw new TerraStaticGlbRendererError('HDR extension pipeline requires rgba16float');
  if (device.limits.maxBindGroups < 3) throw new TerraStaticGlbRendererError('IOR+specular+clearcoat direct path requires three bind groups');
  const scopes: ErrorScopeStack = { count: 0 };
  try {
    device.pushErrorScope('out-of-memory'); scopes.count += 1;
    device.pushErrorScope('validation'); scopes.count += 1;
    const shader = device.createShaderModule({
      label: 'Terra static IOR + specular + clearcoat PBR shader (208-byte material)',
      code: rendererShader(composeTerraViewerIorSpecularClearcoatShader(), hdrLinear ? 'hdr-linear' : 'sdr'),
    });
    const material = device.createBindGroupLayout({
      label: 'Terra static IOR + specular + clearcoat material layout (208 bytes)',
      entries: [
        { binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform', minBindingSize: 208 } },
        ...[1, 3, 5, 7, 9].map((binding) => ({ binding, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' as const, viewDimension: '2d' as const } })),
        ...[2, 4, 6, 8, 10].map((binding) => ({ binding, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' as const } })),
      ],
    });
    const pipelineLayout = device.createPipelineLayout({
      label: 'Terra static IOR + specular + clearcoat pipeline layout',
      bindGroupLayouts: [layouts.scene, material, layouts.model],
    });
    const descriptor: GPURenderPipelineDescriptor = {
      label: 'Terra static OPAQUE IOR + specular + clearcoat direct pipeline',
      layout: pipelineLayout,
      vertex: {
        module: shader,
        entryPoint: 'vertexMain',
        buffers: [VIEWER_VERTEX_LAYOUT],
      },
      fragment: { module: shader, entryPoint: 'fragmentMain', targets: [{ format }] },
      primitive: { topology: 'triangle-list', frontFace: 'ccw', cullMode: 'back' },
      depthStencil: { format: DEPTH_FORMAT, depthWriteEnabled: true, depthCompare: 'less' },
    };
    const pipeline = device.createRenderPipeline(descriptor);
    const mirroredPipeline = device.createRenderPipeline({
      ...descriptor,
      label: 'Terra static OPAQUE IOR + specular + clearcoat direct mirrored pipeline',
      primitive: { topology: 'triangle-list', frontFace: 'cw', cullMode: 'back' },
    });
    const scopeErrors = popErrorScopes(device, scopes);
    const compilationPromise = readCompilationError(shader);
    const [errors, compilation] = await Promise.all([scopeErrors, compilationPromise]);
    if (compilation) throw new TerraStaticGlbRendererError('IOR + specular + clearcoat shader compilation failed: ' + compilation);
    const deferred = errors.find((error) => error !== null);
    if (deferred) throw new TerraStaticGlbRendererError('IOR + specular + clearcoat pipeline setup failed: ' + deferred.message);
    return { material, pipelineLayout, pipeline, mirroredPipeline };
  } catch (error) {
    if (scopes.count > 0) await popErrorScopes(device, scopes).catch(() => []);
    throw error instanceof TerraStaticGlbRendererError
      ? error
      : new TerraStaticGlbRendererError('IOR + specular + clearcoat pipeline setup failed', { cause: error });
  }
}

