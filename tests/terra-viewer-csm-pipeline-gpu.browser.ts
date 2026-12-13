import { createViewerCascadedShadowController } from '../src/terra/viewer/lighting/viewer-cascaded-shadow-controller.ts';
import { createTerraViewerCsmPipelineGroup, type TerraViewerCsmPipelineVariant } from '../src/terra/viewer/lighting/viewer-csm-pipeline-builder.ts';
import { TerraViewerCsmSplitBlendLifecycle } from '../src/terra/viewer/lighting/viewer-csm-split-blend-lifecycle.ts';
import type { TerraViewerCsmSplitBlendPipelineSets } from '../src/terra/viewer/lighting/viewer-csm-split-blend-mode.ts';
import { createViewerPbrPipelineLayouts } from '../src/terra/viewer/viewer-pipeline-layouts.ts';
import { TERRA_VIEWER_CSM_UNIFORM_BYTES } from '../src/terra/viewer/lighting/viewer-csm-shader.ts';
import { terraViewerCsmBox9ShadowShader, terraViewerCsmCross5ShadowShader } from '../src/terra/viewer/lighting/viewer-csm-filter-shader.ts';
import type { TerraDirectionalShadowPcfPattern } from '../src/terra/lighting/shadows/directional-shadow-filter.ts';
import type { TerraViewerCsmPipelineGroup } from '../src/terra/viewer/lighting/viewer-csm-pipeline-builder.ts';

const output = document.querySelector<HTMLPreElement>('#result')!;
const SHADER_TARGET_FORMAT: GPUTextureFormat = 'rgba16float';
const VARIANTS: readonly TerraViewerCsmPipelineVariant[] = [
  'opaque', 'mirrored', 'doubleSided', 'mirroredDoubleSided',
];

function assert(condition: boolean, message: string): asserts condition {
  if (!condition) throw new Error(message);
}

function assertRecordKeys(record: object, keys: readonly string[], message: string): void {
  const actual = Object.keys(record).sort();
  const expected = [...keys].sort();
  assert(JSON.stringify(actual) === JSON.stringify(expected),
    message + ' (actual ' + JSON.stringify(actual) + ', expected ' + JSON.stringify(expected) + ')');
}

function makeCsmSceneLayout(device: GPUDevice): GPUBindGroupLayout {
  return device.createBindGroupLayout({
    label: 'fixture: production CSM scene ABI',
    entries: [
      { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT,
        buffer: { type: 'uniform', minBindingSize: 112 } },
      { binding: 1, visibility: GPUShaderStage.FRAGMENT,
        buffer: { type: 'uniform', minBindingSize: 160 } },
      { binding: 2, visibility: GPUShaderStage.FRAGMENT,
        buffer: { type: 'uniform', minBindingSize: 96 } },
      { binding: 3, visibility: GPUShaderStage.FRAGMENT,
        buffer: { type: 'uniform', minBindingSize: TERRA_VIEWER_CSM_UNIFORM_BYTES } },
    ],
  });
}

function createPipelineVariantFactory(
  device: GPUDevice,
  layout: GPUPipelineLayout,
  outputFormat: GPUTextureFormat,
  failVariant?: TerraViewerCsmPipelineVariant,
) {
  // WebGPU error scopes are device-global stack state. Serialize create calls
  // so each push/create/pop sequence remains synchronous and cannot interleave.
  let serial = Promise.resolve();

  return (shaderSource: string, variant: TerraViewerCsmPipelineVariant): Promise<GPURenderPipeline> => {
    const result = serial.then(async () => {
      const module = device.createShaderModule({
        label: 'production CSM candidate ' + variant,
        code: shaderSource,
      });
      const compilation = await module.getCompilationInfo();
      const errors = compilation.messages.filter(message => message.type === 'error');
      assert(errors.length === 0,
        'WGSL compile failed for ' + variant + ': ' + errors.map(error => error.message).join(' | '));

      const mirrored = variant === 'mirrored' || variant === 'mirroredDoubleSided';
      const doubleSided = variant === 'doubleSided' || variant === 'mirroredDoubleSided';
      device.pushErrorScope('validation');
      let pipeline: GPURenderPipeline | undefined;
      let creationError: unknown;
      try {
        pipeline = device.createRenderPipeline({
          label: 'production CSM ' + variant + (failVariant === variant ? ' injected failure' : ''),
          layout,
          vertex: {
            module,
            entryPoint: 'vertexMain',
            buffers: [{
              arrayStride: 64,
              attributes: [
                { shaderLocation: 0, offset: 0, format: 'float32x3' },
                { shaderLocation: 1, offset: 12, format: 'float32x3' },
                { shaderLocation: 2, offset: 24, format: 'float32x2' },
                { shaderLocation: 3, offset: 32, format: 'float32x4' },
                { shaderLocation: 4, offset: 48, format: 'float32x4' },
              ],
            }],
          },
          fragment: {
            module,
            entryPoint: 'fragmentMain',
            targets: [{ format: outputFormat }],
          },
          primitive: {
            topology: failVariant === variant ? 'invalid-topology' as GPUPrimitiveTopology : 'triangle-list',
            frontFace: mirrored ? 'cw' : 'ccw',
            cullMode: doubleSided ? 'none' : 'back',
          },
          depthStencil: {
            format: 'depth24plus',
            depthWriteEnabled: true,
            depthCompare: 'less',
          },
        });
      } catch (error) {
        creationError = error;
      }
      const validationError = await device.popErrorScope();
      if (creationError) throw creationError;
      if (validationError) throw new Error('Pipeline validation failed for ' + variant + ': ' + validationError.message);
      if (!pipeline) throw new Error('Pipeline creation returned no pipeline for ' + variant);
      return pipeline;
    });
    serial = result.then(() => undefined, () => undefined);
    return result;
  };
}

function validateGroup(group: TerraViewerCsmPipelineGroup<GPURenderPipeline>, expectedPattern: TerraDirectionalShadowPcfPattern, expectedFraction: number): void {
  assert(group.pattern === expectedPattern, 'pipeline group pattern mismatch');
  assert(group.overlapFraction === Math.fround(expectedFraction), 'pipeline metadata fraction mismatch');
  assertRecordKeys(group.pipelines, VARIANTS, 'pipeline group must contain every material/sidedness variant');
  assert(group.shaderSource.includes('vertexMain') && group.shaderSource.includes('fragmentMain'),
    'candidate must be the production viewer shader');
  if (expectedFraction === 0) {
    assert(!group.shaderSource.includes('terraCascadedDirectionalShadowBlended('),
      'fraction zero must use existing hard-split shader path');
  } else {
    assert(group.shaderSource.includes('terraCascadedDirectionalShadowBlended('),
      'positive overlap must use generated visibility blend helper');
    assert(group.shaderSource.includes('TERRA_CSM_OVERLAP_FRACTION: f32 = ' + Math.fround(expectedFraction)),
      'WGSL overlap constant must match group metadata');
  }
}

async function run(): Promise<void> {
  if (!navigator.gpu) throw new Error('WebGPU unavailable');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('No WebGPU adapter');
  const device = await adapter.requestDevice();
  const uncaptured: GPUError[] = [];
  device.addEventListener('uncapturederror', event => uncaptured.push((event as GPUUncapturedErrorEvent).error));

  let controller: Awaited<ReturnType<typeof createViewerCascadedShadowController>> | undefined;
  try {
    const baseLayouts = createViewerPbrPipelineLayouts(device, {
      sceneUniformBytes: 112,
      diffuseShUniformBytes: 160,
      shadowUniformBytes: 96,
      materialUniformBytes: 160,
      modelUniformBytes: 144,
    });
    const initialConfig = {
      width: 32,
      height: 32,
      cascadeCount: 3,
      depthBias: 2,
      depthBiasSlopeScale: 1.5,
      maxDepthBytes: 2 * 1024 * 1024,
      logarithmicBlend: 0.5,
      lightDepthPadding: 16,
      overlapFraction: 0,
    } as const;
    controller = await createViewerCascadedShadowController(device, initialConfig);
    controller.setEnabled(true);
    const csmSceneLayout = makeCsmSceneLayout(device);
    const csmPipelineLayout = device.createPipelineLayout({
      label: 'fixture: production viewer four-group CSM layout',
      bindGroupLayouts: [
        csmSceneLayout,
        baseLayouts.material,
        baseLayouts.model,
        controller.receiverBindGroupLayout!,
      ],
    });
    const createVariant = createPipelineVariantFactory(device, csmPipelineLayout, SHADER_TARGET_FORMAT);

    const hardBox9 = await createTerraViewerCsmPipelineGroup('box9', 0, createVariant);
    const hardCross5 = await createTerraViewerCsmPipelineGroup('cross5', 0, createVariant);
    const overlapBox9 = await createTerraViewerCsmPipelineGroup('box9', 0.5, createVariant);
    const overlapCross5 = await createTerraViewerCsmPipelineGroup('cross5', 0.5, createVariant);
    validateGroup(hardBox9, 'box9', 0);
    validateGroup(hardCross5, 'cross5', 0);
    validateGroup(overlapBox9, 'box9', 0.5);
    validateGroup(overlapCross5, 'cross5', 0.5);

    const lifecycle = new TerraViewerCsmSplitBlendLifecycle(hardBox9);
    const prepared: TerraViewerCsmSplitBlendPipelineSets<TerraViewerCsmPipelineGroup<GPURenderPipeline>> = {
      hardSplit: { box9: hardBox9, cross5: hardCross5 },
      overlap: {
        fraction: overlapBox9.overlapFraction,
        byPattern: { box9: overlapBox9, cross5: overlapCross5 },
      },
    };
    const blendResult = await lifecycle.request('cross5', 0.5, prepared, async fraction =>
      controller!.reconfigure({ ...controller!.config, overlapFraction: fraction }),
    );
    assert(blendResult.status === 'committed', 'controller must commit before overlap group becomes active');
    assert(lifecycle.active.pipeline === overlapCross5, 'active pipeline must match requested cross5 overlap group');
    assert(lifecycle.active.activeFraction === overlapCross5.overlapFraction, 'active fraction must match compiled group metadata');
    assert(controller.config.overlapFraction === overlapCross5.overlapFraction, 'controller fits must use exactly the compiled WGSL fraction');

    // Create one real validation failure in an otherwise valid candidate set.
    // The builder must withhold the entire partial group.
    let failedCandidateRejected = false;
    let failedCandidateReason = '';
    try {
      const failingVariantFactory = createPipelineVariantFactory(
        device, csmPipelineLayout, SHADER_TARGET_FORMAT, 'mirrored',
      );
      await createTerraViewerCsmPipelineGroup('box9', 0.25, failingVariantFactory);
    } catch (error) {
      failedCandidateRejected = true;
      failedCandidateReason = error instanceof Error ? error.message : String(error);
    }
    assert(failedCandidateRejected,
      'injected GPU validation failure must reject the whole candidate group: ' + failedCandidateReason);

    const beforeFallbackGroups: TerraViewerCsmSplitBlendPipelineSets<TerraViewerCsmPipelineGroup<GPURenderPipeline>> = {
      hardSplit: { box9: hardBox9, cross5: hardCross5 },
      overlap: {
        fraction: overlapBox9.overlapFraction,
        byPattern: { box9: overlapBox9, cross5: overlapCross5 },
      },
    };
    const calls: number[] = [];
    const fallbackResult = await lifecycle.request('box9', 0.25, beforeFallbackGroups, async fraction => {
      calls.push(fraction);
      return controller!.reconfigure({ ...controller!.config, overlapFraction: fraction });
    });
    assert(fallbackResult.status === 'committed', 'failed candidate should fall back to an available hard pipeline');
    assert(lifecycle.active.pipeline === hardBox9, 'failed/mismatched candidate must keep the complete box9 hard group');
    assert(lifecycle.active.activeFraction === 0, 'hard fallback must use hard-split receiver fits');
    assert(lifecycle.active.fellBack, 'selector must report overlap fallback');
    assert(controller.config.overlapFraction === 0, 'controller must return to hard fits before hard pipeline is published');
    assert(JSON.stringify(calls) === JSON.stringify([0]), 'fallback must reconfigure controller to fraction zero exactly once');
    assert(uncaptured.length === 0, 'uncaptured GPU error: ' + (uncaptured[0]?.message ?? ''));

    output.textContent = JSON.stringify({
      status: 'PASS',
      compiledGroups: [
        { pattern: hardBox9.pattern, overlapFraction: hardBox9.overlapFraction, variants: Object.keys(hardBox9.pipelines) },
        { pattern: hardCross5.pattern, overlapFraction: hardCross5.overlapFraction, variants: Object.keys(hardCross5.pipelines) },
        { pattern: overlapBox9.pattern, overlapFraction: overlapBox9.overlapFraction, variants: Object.keys(overlapBox9.pipelines) },
        { pattern: overlapCross5.pattern, overlapFraction: overlapCross5.overlapFraction, variants: Object.keys(overlapCross5.pipelines) },
      ],
      activeAfterReconfigure: {
        pattern: lifecycle.active.activePattern,
        fraction: lifecycle.active.activeFraction,
        controllerFraction: controller.config.overlapFraction,
      },
      failedCandidateFallback: {
        rejectedAsWholeGroup: failedCandidateRejected,
        failureReason: failedCandidateReason,
        selectedPattern: lifecycle.active.activePattern,
        selectedFraction: lifecycle.active.activeFraction,
        controllerFractions: calls,
      },
      note: 'Compiles the production CSM viewer WGSL and pipeline layouts for all four draw variants. The failed candidate intentionally injects one WebGPU validation error; this verifies atomic fallback, not visual quality.',
    }, null, 2);
  } finally {
    controller?.dispose();
    device.destroy();
  }
}

void run().catch(error => {
  output.textContent = 'FAIL: ' + (error instanceof Error ? error.stack : String(error));
});
