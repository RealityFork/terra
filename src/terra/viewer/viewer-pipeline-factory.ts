import { VIEWER_VERTEX_LAYOUT } from './geometry/viewer-vertex-layout.ts';
import { createViewerSkinnedPntNormalMapVertexBufferLayouts } from './animation/viewer-skinning-pnt-normal-map-plan.ts';
import { createViewerSkinnedPrimitiveState, createViewerSkinnedVertexBufferLayouts } from './animation/viewer-skinning-vertex-layout.ts';
import { TERRA_VIEWER_PBR_UV1_VERTEX_BUFFER_LAYOUT, withTerraViewerPbrTextureUv1 } from './materials/viewer-pbr-texture-uv1.ts';
import { withTerraViewerNormalOcclusionTextureUv } from './materials/viewer-normal-occlusion-texture-uv.ts';
import { withGltfUnlitViewerShader } from '../gltf/materials/gltf-unlit-viewer-shader.ts';
import { terraViewerShader, terraViewerShadowShader, terraViewerSsaoShader, terraViewerShadowSsaoShader } from './materials/viewer-shader.ts';
import { createTerraViewerCsmPcfShader } from './lighting/viewer-csm-filter-shader.ts';
import { withTerraSpecularIbl } from '../lighting/environment/specular-ibl-shader.ts';
import type { TerraDirectionalShadowPcfPattern } from '../lighting/shadows/directional-shadow-filter.ts';

export type ViewerPbrUv1PipelineVariants = { direct: readonly GPURenderPipeline[] };
export type ViewerNormalOcclusionPipelineVariants = { direct: readonly GPURenderPipeline[]; directUv1: readonly GPURenderPipeline[] };
export type ViewerUnlitPipelineVariants = { direct: GPURenderPipeline[]; directTransparent: GPURenderPipeline[];
  shadow: GPURenderPipeline[]; ssao: GPURenderPipeline[]; ssaoShadow: GPURenderPipeline[] };
export interface ViewerPipelineLayouts {
  readonly sceneBindGroup?: GPUBindGroup;
  readonly materialLayout?: GPUBindGroupLayout; readonly modelLayout?: GPUBindGroupLayout;
  readonly pipelineLayout?: GPUPipelineLayout; readonly normalOcclusionMaterialLayout?: GPUBindGroupLayout;
  readonly normalOcclusionPipelineLayout?: GPUPipelineLayout; readonly shadowPipelineLayout?: GPUPipelineLayout;
  readonly csmPipelineLayout?: GPUPipelineLayout; readonly ssaoDirectPipelineLayout?: GPUPipelineLayout;
  readonly ssaoShadowPipelineLayout?: GPUPipelineLayout; readonly specularDirectPipelineLayout?: GPUPipelineLayout;
}

const HDR_COLOR_FORMAT: GPUTextureFormat = 'rgba16float';
const viewerShader = terraViewerShader;

/** Creates viewer pipeline variants against the current renderer-owned layouts. */
export function createViewerPipelineFactory(getLayouts: () => ViewerPipelineLayouts) {
async function createPipeline(
  device: GPUDevice,
  format: GPUTextureFormat,
  doubleSided: boolean,
  mirrored: boolean,
  transparent = false,
  shadowed = false,
  withSsao = false,
  specular = false,
  skinned = false,
  csm = false,
  csmPcfPattern: TerraDirectionalShadowPcfPattern = 'box9',
  skinnedPntNormalMap = false,
  csmShaderSource?: string,
  unlitVariant = false,
  pbrUv1 = false,
  normalOcclusionUv = false,
): Promise<GPURenderPipeline> {
  if (skinnedPntNormalMap && !skinned) throw new Error('PNT normal-map layout requires a skinned pipeline.');
  const morphSkinCsmPnt = csm && skinned && skinnedPntNormalMap;
  if (specular && (shadowed || withSsao || skinned || csm)) throw new Error('Specular IBL pipelines are direct-only.');
  if (skinned && (shadowed || withSsao || transparent || (csm && !morphSkinCsmPnt))) {
    throw new Error('Skinning pipelines support direct OPAQUE draws, plus the validated morph+skin PNT CSM path.');
  }
  if (csm && (shadowed || withSsao || transparent || specular || (skinned && !morphSkinCsmPnt))) {
    throw new Error('CSM pipelines support static OPAQUE draws and the validated morph+skin PNT path only.');
  }
  const pbrSource = csm ? (csmShaderSource ?? createTerraViewerCsmPcfShader(csmPcfPattern)) : specular ? withTerraSpecularIbl(viewerShader) : withSsao ? (shadowed ? terraViewerShadowSsaoShader : terraViewerSsaoShader) : (shadowed ? terraViewerShadowShader : viewerShader);
  if (pbrUv1 && (skinned || csm || specular || withSsao || shadowed || transparent || unlitVariant)) {
    throw new Error('TEXCOORD_1 MR/emissive pipelines are limited to static direct OPAQUE PBR draws.');
  }
  if (normalOcclusionUv && (skinned || csm || specular || withSsao || shadowed || transparent || unlitVariant)) {
    throw new Error('224-byte normal/occlusion pipelines are limited to static direct OPAQUE PBR draws.');
  }
  let shaderSource = pbrUv1 ? withTerraViewerPbrTextureUv1(pbrSource) : pbrSource;
  if (normalOcclusionUv) shaderSource = withTerraViewerNormalOcclusionTextureUv(shaderSource);
  // Selected-LOD Hi-Z may use this exact opaque PBR coverage in a separate depth pipeline.
  if (!unlitVariant && !pbrUv1 && !normalOcclusionUv && !skinned && !csm &&
      !shadowed && !withSsao && !specular && !transparent) {
    const invariantSource = shaderSource.replace('@builtin(position) clipPosition:', '@invariant @builtin(position) clipPosition:');
    if (invariantSource === shaderSource) throw new Error('Viewer PBR position invariant seam is missing.');
    shaderSource = invariantSource;
  }
  const module = device.createShaderModule({
    label: `Terra ${unlitVariant ? 'unlit' : 'PBR'} ${csm ? 'cascaded-shadow' : skinnedPntNormalMap ? 'GPU-skinned PNT normal-map' : skinned ? 'GPU-skinned' : specular ? 'specular IBL' : withSsao ? 'SSAO' : shadowed ? 'directional-shadow' : 'direct'} GLB viewer`,
    code: unlitVariant ? withGltfUnlitViewerShader(pbrSource) : shaderSource,
  });
  const compilation = await module.getCompilationInfo();
  const errors = compilation.messages
    .filter((message) => message.type === 'error')
    .map((message) => `line ${message.lineNum}: ${message.message}`);
  if (errors.length > 0) throw new Error(`Viewer WGSL compilation failed:\n${errors.join('\n')}`);

  const { sceneBindGroup, materialLayout, modelLayout, pipelineLayout, normalOcclusionMaterialLayout,
    normalOcclusionPipelineLayout, shadowPipelineLayout, csmPipelineLayout, ssaoDirectPipelineLayout,
    ssaoShadowPipelineLayout, specularDirectPipelineLayout } = getLayouts();
  if (!sceneBindGroup || !materialLayout || !modelLayout || !pipelineLayout ||
      (normalOcclusionUv && (!normalOcclusionMaterialLayout || !normalOcclusionPipelineLayout)) ||
      (shadowed && !shadowPipelineLayout) || (csm && !csmPipelineLayout) ||
      (withSsao && (!ssaoDirectPipelineLayout || !ssaoShadowPipelineLayout)) ||
      (specular && !specularDirectPipelineLayout)) {
    throw new Error('Viewer bind group layouts are not initialized.');
  }
  device.pushErrorScope('validation');
  let pipeline: GPURenderPipeline | undefined;
  let pipelineCreationError: unknown;
  try {
    pipeline = device.createRenderPipeline({
    label: `Terra ${csm ? 'cascaded shadow' : skinnedPntNormalMap ? 'GPU-skinned PNT normal-map direct' : skinned ? 'GPU-skinned direct' : specular ? 'specular IBL' : shadowed ? 'directional shadow' : transparent ? 'transparent' : 'opaque/masked'} ${doubleSided ? 'double-sided' : 'single-sided'} ${mirrored ? 'mirrored' : 'standard'} PBR pipeline`,
    layout: normalOcclusionUv ? normalOcclusionPipelineLayout! :
      csm ? csmPipelineLayout! : specular ? specularDirectPipelineLayout! :
        withSsao ? (shadowed ? ssaoShadowPipelineLayout! : ssaoDirectPipelineLayout!) :
          (shadowed ? shadowPipelineLayout! : pipelineLayout),
    vertex: {
      module,
      entryPoint: 'vertexMain',
      buffers: skinnedPntNormalMap
        ? createViewerSkinnedPntNormalMapVertexBufferLayouts()
        : skinned ? createViewerSkinnedVertexBufferLayouts()
          : pbrUv1 ? [VIEWER_VERTEX_LAYOUT, TERRA_VIEWER_PBR_UV1_VERTEX_BUFFER_LAYOUT]
            : [VIEWER_VERTEX_LAYOUT],
    },
    fragment: {
      module,
      entryPoint: 'fragmentMain',
      targets: [{
        format,
        ...(transparent ? {
          blend: {
            color: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha', operation: 'add' },
            alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
          },
        } : {}),
      }],
    },
    primitive: skinned
      ? createViewerSkinnedPrimitiveState(mirrored)
      : {
        topology: 'triangle-list',
        frontFace: mirrored ? 'cw' : 'ccw',
        cullMode: doubleSided ? 'none' : 'back',
      },
    depthStencil: {
      format: 'depth24plus',
      depthWriteEnabled: !transparent,
      depthCompare: 'less',
    },
    });
  } catch (error) {
    pipelineCreationError = error;
  }
  const validationError = await device.popErrorScope();
  if (pipelineCreationError) throw pipelineCreationError;
  if (validationError) throw new Error(`Unable to create render pipeline: ${validationError.message}`);
  if (!pipeline) throw new Error('Unable to create render pipeline.');
  return pipeline;
}

async function createViewerPbrUv1PipelineVariants(device: GPUDevice): Promise<ViewerPbrUv1PipelineVariants> {
  const direct: GPURenderPipeline[] = [];
  for (let index = 0; index < 4; index += 1) {
    direct.push(await createPipeline(
      device, HDR_COLOR_FORMAT, (index & 2) !== 0, (index & 1) !== 0,
      false, false, false, false, false, false, 'box9', false, undefined, false, true,
    ));
  }
  return { direct };
}

async function createViewerNormalOcclusionPipelineVariants(device: GPUDevice): Promise<ViewerNormalOcclusionPipelineVariants> {
  const direct: GPURenderPipeline[] = [];
  const directUv1: GPURenderPipeline[] = [];
  for (let index = 0; index < 4; index += 1) {
    const common = [device, HDR_COLOR_FORMAT, (index & 2) !== 0, (index & 1) !== 0,
      false, false, false, false, false, false, 'box9', false, undefined, false] as const;
    direct.push(await createPipeline(...common, false, true));
    directUv1.push(await createPipeline(...common, true, true));
  }
  return { direct, directUv1 };
}

async function createViewerUnlitPipelineVariants(device: GPUDevice): Promise<ViewerUnlitPipelineVariants> {
  const variants: ViewerUnlitPipelineVariants = {
    direct: [],
    directTransparent: [],
    shadow: [],
    ssao: [],
    ssaoShadow: [],
  };
  for (let index = 0; index < 4; index += 1) {
    const mirrored = (index & 1) !== 0;
    const doubleSided = (index & 2) !== 0;
    const create = (transparent: boolean, shadowed: boolean, withSsao: boolean) =>
      createPipeline(
        device, HDR_COLOR_FORMAT, doubleSided, mirrored, transparent, shadowed, withSsao,
        false, false, false, 'box9', false, undefined, true,
      );
    variants.direct.push(await create(false, false, false));
    variants.directTransparent.push(await create(true, false, false));
    variants.shadow.push(await create(false, true, false));
    variants.ssao.push(await create(false, false, true));
    variants.ssaoShadow.push(await create(false, true, true));
  }
  return variants;
}

  return { createPipeline, createViewerPbrUv1PipelineVariants, createViewerNormalOcclusionPipelineVariants, createViewerUnlitPipelineVariants };
}
