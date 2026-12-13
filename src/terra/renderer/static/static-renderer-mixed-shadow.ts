import { createDirectionalShadowMap } from '../../lighting/shadows/directional-shadow.ts';
import {
  createTerraPunctualSpotShadowMap,
  prepareTerraPunctualSpotShadowUniform,
  TERRA_PUNCTUAL_SPOT_SHADOW_UNIFORM_BYTES,
  TERRA_PUNCTUAL_SPOT_SHADOW_WGSL,
  type TerraSpotShadowFrame,
} from '../../gltf/lighting/gltf-punctual-spot-shadow.ts';
import { composeTerraPbrMultiLightShader, TERRA_PATCH_GI_PBR_BRIDGE_MAX_LIGHT_BYTES } from '../../gi/patch/patch-gi-pbr-bridge.ts';
import { TerraStaticGlbRendererError } from './static-renderer-error.ts';
import { VIEWER_VERTEX_LAYOUT } from '../../viewer/geometry/viewer-vertex-layout.ts';
import { DEPTH_FORMAT, popErrorScopes, readCompilationError, rendererShader, type ErrorScopeStack } from './static-renderer-extension-pipelines.ts';
import { withTerraViewerNormalOcclusionTextureUv } from '../../viewer/materials/viewer-normal-occlusion-texture-uv.ts';
import { terraViewerShadowShader } from '../../viewer/materials/viewer-shader.ts';
import { composeTerraViewerBoundedTransmissionShader } from '../../viewer/materials/viewer-transmission-shader.ts';
import { withTerraStaticReceiverPlaneShadow } from './static-renderer-receiver-plane-shadow.ts';

const TRANSMISSION_BACKGROUND_TEXTURE = 5;
const TRANSMISSION_BACKGROUND_SAMPLER = 6;
const SPOT_RECEIVER_BIAS_METERS = 0.008;

function replaceShaderSeam(source: string, marker: string, replacement: string): string {
  if (source.split(marker).length !== 2) throw new TerraStaticGlbRendererError('Mixed shadow shader seam changed: ' + marker);
  return source.replace(marker, replacement);
}

function composeMixedShadowShader(hdr: boolean, normalOcclusionUv: boolean, receiverPlanePcf: boolean): string {
  let shader = receiverPlanePcf ? withTerraStaticReceiverPlaneShadow(terraViewerShadowShader) : terraViewerShadowShader;
  shader = replaceShaderSeam(shader,
    '@group(3) @binding(0) var terraShadowDepth:', '@group(3) @binding(2) var terraShadowDepth:');
  shader = replaceShaderSeam(shader,
    '@group(3) @binding(1) var terraShadowCompare:', '@group(3) @binding(3) var terraShadowCompare:');
  shader = replaceShaderSeam(shader, 'linearRadiance = directionalDirect *', 'linearRadiance += directionalDirect *');
  const spot = replaceShaderSeam(TERRA_PUNCTUAL_SPOT_SHADOW_WGSL,
    '@group(3) @binding(0) var terraSpotShadowDepth:', '@group(3) @binding(4) var terraSpotShadowDepth:');
  const perspectiveSpot = replaceShaderSeam(spot, '  padding: f32,', '  perspectiveDepthScale: f32,');
  shader = composeTerraPbrMultiLightShader(rendererShader(shader, hdr ? 'hdr-linear' : 'sdr'), 0);
  shader = replaceShaderSeam(shader, 'fn terraPatchGiPbrDirect(', perspectiveSpot + '\nfn terraPatchGiPbrDirect(');
  shader = replaceShaderSeam(shader, '          total += terraPbrDirectLighting(\n            baseColor, metallic, roughness, normal, viewDirection, toLight,\n            colorIntensity * (punctual.w / pbrAttenuation), distance, pbrRange);',
    ['          var visibility = 1.0;',
      '          if (index == terraSpotShadow.sourceKey.x) {',
      '            let clip = terraSpotShadow.lightViewProjection * vec4<f32>(worldPosition, 1.0);',
      '            if (clip.w > 0.0) {',
      // Convert a small light-space distance to a projected depth difference.
      '              let offset = min(terraSpotShadow.receiverBias, clip.w * 0.5);',
      '              let depthBias = min(0.1, terraSpotShadow.perspectiveDepthScale * offset / (clip.w * (clip.w - offset)));',
      '              visibility = terraSpotShadowVisibility(clip, terraSpotShadow.texelSize, depthBias, terraSpotShadow.sourceKey.y);',
      '            }',
      '          }',
      '          total += visibility * terraPbrDirectLighting(',
      '            baseColor, metallic, roughness, normal, viewDirection, toLight,',
      '            colorIntensity * (punctual.w / pbrAttenuation), distance, pbrRange);',
    ].join('\n'));
  return normalOcclusionUv ? withTerraViewerNormalOcclusionTextureUv(shader) : shader;
}

export async function createTerraStaticMixedShadowResources(device: GPUDevice, inputs: {
  readonly format: GPUTextureFormat;
  readonly directionalMapSize: number;
  readonly comparisonFilter?: 'nearest' | 'linear';
  readonly spotMapSize: number;
  readonly sceneBuffer: GPUBuffer;
  readonly shBuffer: GPUBuffer;
  readonly lightPacketBuffer: GPUBuffer;
  readonly materialLayout: GPUBindGroupLayout;
  readonly transmissionMaterialLayout?: GPUBindGroupLayout;
  readonly modelLayout: GPUBindGroupLayout;
  readonly hdr: boolean;
  readonly normalOcclusionUv: boolean;
}) {
  const scopes: ErrorScopeStack = { count: 0 };
  let directional: Awaited<ReturnType<typeof createDirectionalShadowMap>> | undefined;
  let spotTarget: Awaited<ReturnType<typeof createTerraPunctualSpotShadowMap>> | undefined;
  let spot: Awaited<ReturnType<typeof createDirectionalShadowMap>> | undefined;
  let directionalBuffer: GPUBuffer | undefined;
  let spotBuffer: GPUBuffer | undefined;
  const dispose = async () => {
    try { spot?.destroy(); } catch { /* device loss */ }
    try { directional?.destroy(); } catch { /* device loss */ }
    try { directionalBuffer?.destroy(); } catch { /* device loss */ }
    try { spotBuffer?.destroy(); } catch { /* device loss */ }
    await spotTarget?.dispose();
  };
  try {
    directional = await createDirectionalShadowMap(device, {
      width: inputs.directionalMapSize, height: inputs.directionalMapSize,
      comparisonFilter: inputs.comparisonFilter, respectSidedness: true,
    });
    spotTarget = await createTerraPunctualSpotShadowMap(device, inputs.spotMapSize, inputs.spotMapSize);
    const target = spotTarget.target;
    if (!target) throw new TerraStaticGlbRendererError('Spot shadow target is unavailable');
    spot = await createDirectionalShadowMap(device, {
      width: target.width, height: target.height, respectSidedness: true, depthBiasSlopeScale: 1.5,
    }, target);

    device.pushErrorScope('out-of-memory'); scopes.count += 1;
    device.pushErrorScope('validation'); scopes.count += 1;
    const fragment = GPUShaderStage.FRAGMENT;
    const sceneLayout = device.createBindGroupLayout({ label: 'Terra mixed shadow scene layout', entries: [
      { binding: 0, visibility: GPUShaderStage.VERTEX | fragment, buffer: { type: 'uniform' } },
      { binding: 1, visibility: fragment, buffer: { type: 'uniform' } },
      { binding: 2, visibility: fragment, buffer: { type: 'uniform', minBindingSize: 96 } },
      { binding: 5, visibility: fragment, buffer: { type: 'uniform', minBindingSize: TERRA_PUNCTUAL_SPOT_SHADOW_UNIFORM_BYTES } },
    ] });
    const shadowLayoutEntries: GPUBindGroupLayoutEntry[] = [
      { binding: 0, visibility: fragment, buffer: { type: 'read-only-storage', minBindingSize: TERRA_PATCH_GI_PBR_BRIDGE_MAX_LIGHT_BYTES } },
      { binding: 2, visibility: fragment, texture: { sampleType: 'depth' } },
      { binding: 3, visibility: fragment, sampler: { type: 'comparison' } },
      { binding: 4, visibility: fragment, texture: { sampleType: 'depth' } },
    ];
    const shadowLayout = device.createBindGroupLayout({ label: 'Terra mixed shadow receiver layout', entries: shadowLayoutEntries });
    const layout = device.createPipelineLayout({ bindGroupLayouts: [sceneLayout, inputs.materialLayout, inputs.modelLayout, shadowLayout] });
    directionalBuffer = device.createBuffer({ label: 'Terra mixed directional shadow uniforms', size: 96, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    spotBuffer = device.createBuffer({ label: 'Terra mixed spot shadow uniforms', size: TERRA_PUNCTUAL_SPOT_SHADOW_UNIFORM_BYTES, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const sceneGroup = device.createBindGroup({ layout: sceneLayout, entries: [
      { binding: 0, resource: { buffer: inputs.sceneBuffer } }, { binding: 1, resource: { buffer: inputs.shBuffer } },
      { binding: 2, resource: { buffer: directionalBuffer } }, { binding: 5, resource: { buffer: spotBuffer } },
    ] });
    const shadowEntries: GPUBindGroupEntry[] = [
      { binding: 0, resource: { buffer: inputs.lightPacketBuffer } }, { binding: 2, resource: directional.depthView },
      { binding: 3, resource: directional.comparisonSampler }, { binding: 4, resource: target.view },
    ];
    const shadowGroup = device.createBindGroup({ layout: shadowLayout, entries: shadowEntries });
    const shader = composeMixedShadowShader(inputs.hdr, inputs.normalOcclusionUv, inputs.comparisonFilter !== 'linear');
    const receiverLabel = 'Terra mixed directional and spot shadow receiver';
    const module = device.createShaderModule({ label: receiverLabel, code: shader });
    const makePipelines = (module: GPUShaderModule, layout: GPUPipelineLayout, label: string) => [0, 1, 2, 3].map(side => device.createRenderPipeline({
      label,
      layout,
      vertex: { module, entryPoint: 'vertexMain', buffers: [VIEWER_VERTEX_LAYOUT] },
      fragment: { module, entryPoint: 'fragmentMain', targets: [{ format: inputs.format }] },
      primitive: { topology: 'triangle-list', frontFace: (side & 1) ? 'cw' : 'ccw', cullMode: (side & 2) ? 'none' : 'back' },
      depthStencil: { format: DEPTH_FORMAT, depthWriteEnabled: true, depthCompare: 'less' },
    }));
    const pipelines = makePipelines(module, layout, receiverLabel);
    let transmission: {
      readonly pipelines: readonly GPURenderPipeline[];
      createBackgroundGroup(view: GPUTextureView, sampler: GPUSampler): GPUBindGroup;
    } | undefined;
    let glassModule: GPUShaderModule | undefined;
    if (inputs.transmissionMaterialLayout) {
      const glassLabel = 'Terra mixed shadow transmission receiver';
      const glassShader = composeTerraViewerBoundedTransmissionShader(shader, TRANSMISSION_BACKGROUND_TEXTURE, TRANSMISSION_BACKGROUND_SAMPLER);
      glassModule = device.createShaderModule({
        label: glassLabel,
        code: replaceShaderSeam(glassShader,
          'baseColorLinear, metallic, roughness, normal, viewDirection, lightDirection,',
          'baseColorLinear, metallic, roughness, dielectricF0, transmission, normal, viewDirection, lightDirection,'),
      });
      const glassReceiverLayout = device.createBindGroupLayout({ label: glassLabel, entries: [
        ...shadowLayoutEntries,
        { binding: TRANSMISSION_BACKGROUND_TEXTURE, visibility: fragment, texture: { sampleType: 'float' } },
        { binding: TRANSMISSION_BACKGROUND_SAMPLER, visibility: fragment, sampler: { type: 'filtering' } },
      ] });
      const glassLayout = device.createPipelineLayout({
        bindGroupLayouts: [sceneLayout, inputs.transmissionMaterialLayout, inputs.modelLayout, glassReceiverLayout],
      });
      transmission = {
        pipelines: makePipelines(glassModule, glassLayout, glassLabel),
        createBackgroundGroup(view, sampler) {
          return device.createBindGroup({ label: glassLabel, layout: glassReceiverLayout, entries: [
            ...shadowEntries,
            { binding: TRANSMISSION_BACKGROUND_TEXTURE, resource: view },
            { binding: TRANSMISSION_BACKGROUND_SAMPLER, resource: sampler },
          ] });
        },
      };
    }
    const issue = (await popErrorScopes(device, scopes)).find(error => error);
    const compilation = await readCompilationError(module) ?? (glassModule && await readCompilationError(glassModule));
    if (compilation || issue) throw new TerraStaticGlbRendererError('Mixed shadow receiver GPU error: ' + (compilation ?? issue?.message));

    const directionalUniform = directionalBuffer, spotUniform = spotBuffer;
    return {
      directional, spot, sceneGroup, shadowGroup, pipelines, transmission,
      writeFrame(matrix: Float32Array, direction: number[], radiance: number[], spotFrame: TerraSpotShadowFrame, packetIndex: number) {
        const spotBytes = prepareTerraPunctualSpotShadowUniform(spotFrame, target.width, target.height,
          { receiverBias: SPOT_RECEIVER_BIAS_METERS });
        // The renderer packet is compacted to the active scene's lights.
        new Uint32Array(spotBytes.buffer)[16] = packetIndex;
        // Perspective depth is A - B / z. Store B in the reserved uniform slot.
        new Float32Array(spotBytes.buffer)[21] = spotFrame.nearPlane / (1 - spotFrame.nearPlane / spotFrame.farPlane);
        const data = new Float32Array(24);
        data.set(matrix);
        data.set(direction, 16);
        data.set(radiance, 20);
        device.queue.writeBuffer(directionalUniform, 0, data);
        device.queue.writeBuffer(spotUniform, 0, spotBytes);
      },
      dispose,
    };
  } catch (error) {
    if (scopes.count > 0) await popErrorScopes(device, scopes).catch(() => []);
    await dispose();
    throw error;
  }
}
