import { createCascadedDirectionalShadowMaps, type CascadedShadowGpuMapSet } from '../src/terra/lighting/shadows/cascaded-shadow-gpu.ts';
import type { CascadedShadowVec3, PerspectiveShadowCamera } from '../src/terra/lighting/shadows/cascaded-shadow.ts';
import { createCascadedDirectionalShadowPcfBlendWgsl } from '../src/terra/lighting/shadows/cascaded-shadow-split-blend.ts';
import {
  createViewerCascadedShadowController,
  type ViewerCsmConfig,
  type ViewerCsmGpuResourceFactory,
} from '../src/terra/viewer/lighting/viewer-cascaded-shadow-controller.ts';

const output = document.querySelector<HTMLPreElement>('#result')!;
const MAP_SIZE = 32;
const OVERLAP = 0.5;
const NEAR = 1;
const FAR = 9;
const SPLIT = 5;
const CAMERA: PerspectiveShadowCamera = {
  position: [0, 0, 0],
  forward: [0, 0, -1],
  up: [0, 1, 0],
  verticalFovRadians: Math.PI / 2,
  aspect: 1,
  nearDistance: NEAR,
  farDistance: FAR,
};
const LIGHT: CascadedShadowVec3 = [0, 0, -1];
const CASTERS = [{
  min: [-3, -3, -3.6] as const,
  max: [3, 3, -3.4] as const,
}];
const WORLD_CASTER = new Float32Array([
  -3, -3, -3.5, 3, -3, -3.5, -3, 3, -3.5,
  3, -3, -3.5, 3, 3, -3.5, -3, 3, -3.5,
]);

interface CsmMapCapture extends CascadedShadowGpuMapSet {
  readonly lastDepthMatrices: readonly Float32Array[] | undefined;
}

interface ControllerProbeResult {
  readonly overlapFraction: number;
  readonly viewDepths: readonly number[];
  readonly receiverRanges: readonly (readonly [number, number])[];
  readonly blendHalfWidths: readonly number[];
  readonly casterBoundsStatus: string;
  readonly depthReceiverMatricesMatch: boolean;
  readonly fitsCoverRequiredProbes: boolean;
  readonly visibility: readonly number[];
}

function assert(condition: boolean, message: string): asserts condition {
  if (!condition) throw new Error(message);
}

function assertJsonEqual(actual: unknown, expected: unknown, message = 'browser fixture values differ'): void {
  const actualJson = JSON.stringify(actual);
  const expectedJson = JSON.stringify(expected);
  assert(actualJson === expectedJson,
    message + ` (actual ${actualJson}, expected ${expectedJson})`);
}

function worldToClip(matrix: Float32Array, point: CascadedShadowVec3): readonly [number, number, number, number] {
  return [
    Math.fround(matrix[0]! * point[0] + matrix[4]! * point[1] + matrix[8]! * point[2] + matrix[12]!),
    Math.fround(matrix[1]! * point[0] + matrix[5]! * point[1] + matrix[9]! * point[2] + matrix[13]!),
    Math.fround(matrix[2]! * point[0] + matrix[6]! * point[1] + matrix[10]! * point[2] + matrix[14]!),
    Math.fround(matrix[3]! * point[0] + matrix[7]! * point[1] + matrix[11]! * point[2] + matrix[15]!),
  ];
}

function isInsideFittedMap(clip: readonly [number, number, number, number]): boolean {
  if (!(clip[3] > 0)) return false;
  const x = clip[0] / clip[3];
  const y = clip[1] / clip[3];
  const z = clip[2] / clip[3];
  return x >= -1 && x <= 1 && y >= -1 && y <= 1 && z >= 0 && z <= 1;
}

function matricesEqual(a: readonly Float32Array[], b: readonly Float32Array[]): boolean {
  return a.length === b.length && a.every((matrix, index) => {
    const other = b[index];
    return other !== undefined && matrix.length === other.length &&
      matrix.every((value, component) => Object.is(value, other[component]));
  });
}

function baseConfig(overlapFraction: number): ViewerCsmConfig {
  return {
    width: MAP_SIZE,
    height: MAP_SIZE,
    cascadeCount: 2,
    logarithmicBlend: 0,
    lightDepthPadding: 0,
    overlapFraction,
  };
}

async function executeControllerFrame(
  device: GPUDevice,
  controller: Awaited<ReturnType<typeof createViewerCascadedShadowController>>,
  maps: CsmMapCapture,
  casterBuffer: GPUBuffer,
  config: ViewerCsmConfig,
  viewDepths: readonly number[],
): Promise<ControllerProbeResult> {
  const reconfigured = await controller.reconfigure(config);
  assert(reconfigured, 'controller must commit requested overlap before building this frame fixture');
  const overlapFraction = config.overlapFraction ?? 0;
  const queryCount = viewDepths.length;
  const queryBytes = queryCount * 48;
  const queryLayout = device.createBindGroupLayout({
    entries: [{
      binding: 0,
      visibility: GPUShaderStage.FRAGMENT,
      buffer: { type: 'read-only-storage', minBindingSize: 48 },
    }],
  });
  const code = createCascadedDirectionalShadowPcfBlendWgsl(2, 'cross5', overlapFraction) + `
struct ReceiverProbe {
  viewDepth: f32,
  receiverBias: f32,
  pad0: u32,
  pad1: u32,
  lowerClip: vec4<f32>,
  upperClip: vec4<f32>,
}
@group(1) @binding(0) var<storage, read> probes: array<ReceiverProbe>;
struct FullscreenVertex {
  @builtin(position) position: vec4<f32>,
}
@vertex
fn vs(@builtin(vertex_index) index: u32) -> FullscreenVertex {
  let positions = array<vec2<f32>, 3>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>(3.0, -1.0),
    vec2<f32>(-1.0, 3.0),
  );
  var output: FullscreenVertex;
  output.position = vec4<f32>(positions[index], 0.0, 1.0);
  return output;
}
@fragment
fn fs(@builtin(position) pixel: vec4<f32>) -> @location(0) vec4<f32> {
  let index = u32(pixel.x);
  let probe = probes[index];
  let farDepths = array<f32, 2>(5.0, 9.0);
  let clips = array<vec4<f32>, 2>(probe.lowerClip, probe.upperClip);
  let visibility = terraCascadedDirectionalShadowBlended(
    probe.viewDepth, farDepths, clips, probe.receiverBias);
  return vec4<f32>(visibility, visibility, visibility, 1.0);
}
`;
  const module = device.createShaderModule({ label: 'viewer CSM controller overlap ' + overlapFraction, code });
  const compilation = await module.getCompilationInfo();
  const errors = compilation.messages.filter(message => message.type === 'error');
  assert(errors.length === 0, 'controller overlap WGSL failed: ' + errors.map(error => error.message).join(' | '));

  const outputTexture = device.createTexture({
    label: 'controller overlap one-row visibility target',
    size: [queryCount, 1, 1],
    format: 'rgba8unorm',
    usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
  });
  const readback = device.createBuffer({
    label: 'controller overlap visibility readback',
    size: 256,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  const queryBuffer = device.createBuffer({
    label: 'controller overlap world-point projections',
    size: queryBytes,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
  });
  let pipeline: GPURenderPipeline | undefined;
  device.pushErrorScope('validation');
  try {
    pipeline = device.createRenderPipeline({
      label: 'viewer CSM controller overlap receiver verifier',
      layout: device.createPipelineLayout({
        bindGroupLayouts: [controller.receiverBindGroupLayout!, queryLayout],
      }),
      vertex: { module, entryPoint: 'vs' },
      fragment: { module, entryPoint: 'fs', targets: [{ format: 'rgba8unorm' }] },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
    });
  } finally {
    const validation = await device.popErrorScope();
    assert(validation === null, 'controller overlap pipeline validation failed: ' + (validation?.message ?? ''));
  }
  assert(pipeline, 'controller overlap pipeline was not created');

  let depthReceiverMatricesMatch = false;
  let fitsCoverRequiredProbes = false;
  let casterBoundsStatus = 'not-requested';
  let receiverRanges: (readonly [number, number])[] = [];
  let halfWidths: number[] = [];
  let capturedVisibility: number[] = [];
  try {
    const plan = controller.submitFrame(
      CAMERA,
      LIGHT,
      { positions: casterBuffer, vertexCount: 6, casterCount: 1 },
      (encoder, framePlan) => {
        casterBoundsStatus = framePlan.casterBoundsStatus;
        const depthMatrices = maps.lastDepthMatrices;
        assert(depthMatrices, 'resource wrapper must capture matrices passed to CSM depth rendering');
        depthReceiverMatricesMatch = matricesEqual(
          depthMatrices,
          framePlan.fits.map(fit => fit.lightViewProjection),
        );
        assert(depthReceiverMatricesMatch, 'depth pass and receiver plan must use identical matrices');
        receiverRanges = framePlan.receiverRanges.map(range => [range.nearDistance, range.farDistance] as const);
        halfWidths = [...framePlan.blendHalfWidths];

        const packed = new Float32Array(queryCount * 12);
        let allRequiredMapsContainProbes = true;
        viewDepths.forEach((depth, index) => {
          const worldPoint: CascadedShadowVec3 = [0, 0, -depth];
          const clips = framePlan.fits.map(fit => worldToClip(fit.lightViewProjection, worldPoint));
          const requiredIndexes = overlapFraction > 0
            ? [0, 1]
            : [depth <= SPLIT ? 0 : 1];
          for (const cascadeIndex of requiredIndexes) {
            allRequiredMapsContainProbes &&= isInsideFittedMap(clips[cascadeIndex]!);
          }
          const offset = index * 12;
          packed[offset] = depth;
          packed[offset + 1] = 0;
          packed.set(clips[0]!, offset + 4);
          packed.set(clips[1]!, offset + 8);
        });
        fitsCoverRequiredProbes = allRequiredMapsContainProbes;
        assert(fitsCoverRequiredProbes, 'receiver fit clip coverage failed for required probes');

        device.queue.writeBuffer(queryBuffer, 0, packed);
        const queryGroup = device.createBindGroup({
          layout: queryLayout,
          entries: [{ binding: 0, resource: { buffer: queryBuffer, size: queryBytes } }],
        });
        // Fixture-only upper-map clear gives a known distinct visibility for the
        // blend test. The actual lower map was rendered by controller casters.
        const clearPass = encoder.beginRenderPass({
          label: 'fixture-only upper CSM map clear',
          colorAttachments: [],
          depthStencilAttachment: {
            view: maps.depthViews[1]!,
            depthLoadOp: 'clear',
            depthClearValue: 1,
            depthStoreOp: 'store',
          },
        });
        clearPass.end();

        const receiver = encoder.beginRenderPass({
          label: 'controller CSM overlap receiver probes',
          colorAttachments: [{
            view: outputTexture.createView(),
            loadOp: 'clear',
            storeOp: 'store',
            clearValue: { r: 0, g: 0, b: 0, a: 1 },
          }],
        });
        receiver.setPipeline(pipeline);
        receiver.setBindGroup(0, framePlan.receiverBindGroup);
        receiver.setBindGroup(1, queryGroup);
        receiver.draw(3);
        receiver.end();
        encoder.copyTextureToBuffer(
          { texture: outputTexture },
          { buffer: readback, bytesPerRow: 256, rowsPerImage: 1 },
          { width: queryCount, height: 1, depthOrArrayLayers: 1 },
        );
      },
      CASTERS,
    );
    assert(plan, 'enabled controller should return a frame plan');
    assert(casterBoundsStatus === 'applied', 'casterBounds should expand controller receiver fits');
    assert(depthReceiverMatricesMatch, 'submitted depth matrices must match receiver matrices');
    assert(fitsCoverRequiredProbes, 'controller fits must cover receiver probes');
    assertJsonEqual(receiverRanges, plan.receiverRanges.map(range => [range.nearDistance, range.farDistance]));
    assertJsonEqual(halfWidths, plan.blendHalfWidths);

    await readback.mapAsync(GPUMapMode.READ);
    const bytes = new Uint8Array(readback.getMappedRange().slice(0));
    capturedVisibility = viewDepths.map((_, index) => bytes[index * 4]! / 255);
    readback.unmap();
  } finally {
    for (const buffer of [readback, queryBuffer]) {
      try { if (buffer.mapState === 'mapped') buffer.unmap(); } catch { /* preserve primary failure */ }
      buffer.destroy();
    }
    outputTexture.destroy();
  }

  return {
    overlapFraction,
    viewDepths,
    receiverRanges,
    blendHalfWidths: halfWidths,
    casterBoundsStatus,
    depthReceiverMatricesMatch,
    fitsCoverRequiredProbes,
    visibility: capturedVisibility,
  };
}

async function run(): Promise<void> {
  if (!navigator.gpu) throw new Error('WebGPU unavailable');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('No WebGPU adapter');
  const device = await adapter.requestDevice();
  const uncaptured: GPUError[] = [];
  device.addEventListener('uncapturederror', event => uncaptured.push((event as GPUUncapturedErrorEvent).error));
  const casterBuffer = device.createBuffer({
    label: 'controller caster with caller-provided bounds',
    size: WORLD_CASTER.byteLength,
    usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
  });
  device.queue.writeBuffer(casterBuffer, 0, WORLD_CASTER);

  let actualMaps: CascadedShadowGpuMapSet | undefined;
  let lastDepthMatrices: readonly Float32Array[] | undefined;
  let mapCapture: CsmMapCapture | undefined;
  const resourceFactory: ViewerCsmGpuResourceFactory = async (resourceDevice, options) => {
    actualMaps = await createCascadedDirectionalShadowMaps(resourceDevice, options);
    const wrapped: CsmMapCapture = {
      width: actualMaps.width,
      height: actualMaps.height,
      cascadeCount: actualMaps.cascadeCount,
      depthViews: actualMaps.depthViews,
      comparisonSampler: actualMaps.comparisonSampler,
      receiverBindGroupLayout: actualMaps.receiverBindGroupLayout,
      receiverBindGroup: actualMaps.receiverBindGroup,
      get lastDepthMatrices() { return lastDepthMatrices; },
      renderCastersAndSubmit(casters, matrices) {
        lastDepthMatrices = matrices.map(matrix => new Float32Array(matrix));
        actualMaps!.renderCastersAndSubmit(casters, matrices);
      },
      destroy() { actualMaps!.destroy(); },
    };
    mapCapture = wrapped;
    return wrapped;
  };

  let controller: Awaited<ReturnType<typeof createViewerCascadedShadowController>> | undefined;
  try {
    controller = await createViewerCascadedShadowController(device, baseConfig(0), { resourceFactory });
    controller.setEnabled(true);

    const hardBaseline = await executeControllerFrame(
      device, controller, mapCapture!, casterBuffer, baseConfig(0), [SPLIT, SPLIT + 0.001],
    );
    assert(hardBaseline.overlapFraction === 0, 'hard baseline should report zero overlap');
    assertJsonEqual(hardBaseline.receiverRanges, [[1, 5], [5, 9]]);
    assertJsonEqual(hardBaseline.blendHalfWidths, [0]);
    assertJsonEqual(hardBaseline.visibility.map(value => value < 0.1 ? 0 : 1), [0, 1],
      'fraction zero must preserve hard selection across the split');

    const blend = await executeControllerFrame(
      device, controller, mapCapture!, casterBuffer, baseConfig(OVERLAP), [4, 4.5, 5, 5.5, 6],
    );
    assert(blend.overlapFraction === OVERLAP, 'positive overlap config should be reflected in the frame plan');
    assertJsonEqual(blend.receiverRanges, [[1, 6], [4, 9]]);
    assertJsonEqual(blend.blendHalfWidths, [1]);
    const expected = [0, 0.25, 0.5, 0.75, 1];
    for (let index = 0; index < expected.length; index += 1) {
      assert(Math.abs(blend.visibility[index]! - expected[index]!) <= 0.02,
        'controller overlap depth ' + blend.viewDepths[index] +
        ' expected ' + expected[index] + ', got ' + blend.visibility[index]);
    }
    assert(blend.depthReceiverMatricesMatch && hardBaseline.depthReceiverMatricesMatch,
      'all depth-pass matrices must be identical to receiver frame-plan matrices');
    assert(blend.fitsCoverRequiredProbes && hardBaseline.fitsCoverRequiredProbes,
      'controller fits must cover selected receiver probes');
    assert(blend.casterBoundsStatus === 'applied' && hardBaseline.casterBoundsStatus === 'applied',
      'both frames should execute existing casterBounds expansion');
    assert(uncaptured.length === 0, 'uncaptured GPU error: ' + (uncaptured[0]?.message ?? ''));

    output.textContent = JSON.stringify({
      status: 'PASS',
      hardSplitDepth: SPLIT,
      fraction0Baseline: hardBaseline,
      positiveOverlap: blend,
      note: 'Uses the real viewer CSM controller and GPU map factory with caller-provided casterBounds. A fixture-only upper-map clear creates deterministic contrast to verify blending and matrix/coverage integration; it is not a physical lighting claim.',
    }, null, 2);
  } finally {
    controller?.dispose();
    casterBuffer.destroy();
    device.destroy();
  }
}

void run().catch(error => {
  output.textContent = 'FAIL: ' + (error instanceof Error ? error.stack : String(error));
});
