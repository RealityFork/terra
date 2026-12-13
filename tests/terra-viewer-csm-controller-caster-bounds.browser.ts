import {
  type CascadedShadowFit,
  type CascadedShadowVec3,
  type PerspectiveShadowCamera,
} from '../src/terra/lighting/shadows/cascaded-shadow.ts';
import {
  createViewerCascadedShadowController,
  type ViewerCsmCasterBatch,
  type ViewerCsmFramePlan,
} from '../src/terra/viewer/lighting/viewer-cascaded-shadow-controller.ts';
import { TERRA_CSM_MAX_CASTER_AABBS_PER_EXPANSION } from '../src/terra/lighting/shadows/cascaded-shadow-caster-expansion.ts';
import { cascadedDirectionalShadowWgsl } from '../src/terra/lighting/shadows/cascaded-shadow-gpu.ts';
import { parseStaticSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';
import { deriveViewerCsmWorldCasterBounds } from '../src/terra/viewer/lighting/viewer-cascaded-shadow-caster-bounds.ts';

const result = document.querySelector<HTMLPreElement>('#result')!;
const MAP_SIZE = 64;
const camera: PerspectiveShadowCamera = {
  position: [0, 0, 0], forward: [0, 0, -1], up: [0, 1, 0],
  verticalFovRadians: Math.PI / 3, aspect: 1, nearDistance: 1, farDistance: 10,
};
const rayDirection: CascadedShadowVec3 = [1, 0, -1];
const nodeTranslation: CascadedShadowVec3 = [0.25, 0, 0];

function assert(condition: boolean, message: string): asserts condition {
  if (!condition) throw new Error(message);
}

function lightPoint(fit: CascadedShadowFit, x: number, y: number, depth: number): CascadedShadowVec3 {
  const r = fit.lightRight, u = fit.lightUp, d = fit.lightDirection;
  return [
    r[0] * x + u[0] * y + d[0] * depth,
    r[1] * x + u[1] * y + d[1] * depth,
    r[2] * x + u[2] * y + d[2] * depth,
  ];
}

function buildCasterGlb(fit: CascadedShadowFit, receiver: CascadedShadowVec3): Uint8Array {
  const receiverLightX = fit.lightRight[0] * receiver[0] +
    fit.lightRight[1] * receiver[1] + fit.lightRight[2] * receiver[2];
  const left = Math.min(receiverLightX - 20, fit.lightSpaceBounds.minX - fit.texelWorldSizeX * 4);
  const worldPoints = [
    lightPoint(fit, left, -4, 0.5),
    lightPoint(fit, 0, -4, 0.5),
    lightPoint(fit, left, 4, 0.5),
    lightPoint(fit, 0, -4, 0.5),
    lightPoint(fit, 0, 4, 0.5),
    lightPoint(fit, left, 4, 0.5),
  ];
  const localPositions = new Float32Array(worldPoints.flatMap(point => [
    point[0] - nodeTranslation[0], point[1] - nodeTranslation[1], point[2] - nodeTranslation[2],
  ]));
  const normals = new Float32Array(Array.from({ length: 6 }, () => [0, 0, 1]).flat());
  const binary = new Uint8Array(localPositions.byteLength + normals.byteLength);
  binary.set(new Uint8Array(localPositions.buffer), 0);
  binary.set(new Uint8Array(normals.buffer), localPositions.byteLength);
  const localMin: number[] = [Infinity, Infinity, Infinity];
  const localMax: number[] = [-Infinity, -Infinity, -Infinity];
  for (let vertex = 0; vertex < localPositions.length / 3; vertex += 1) {
    for (let axis = 0; axis < 3; axis += 1) {
      const value = localPositions[vertex * 3 + axis]!;
      localMin[axis] = Math.min(localMin[axis]!, value);
      localMax[axis] = Math.max(localMax[axis]!, value);
    }
  }
  const document = {
    asset: { version: '2.0', generator: 'Terra self-authored CSM controller fixture' },
    scene: 0,
    scenes: [{ nodes: [0] }],
    nodes: [{ mesh: 0, translation: [...nodeTranslation], name: 'off-camera OPAQUE caster' }],
    meshes: [{ primitives: [{ attributes: { POSITION: 0, NORMAL: 1 }, mode: 4 }] }],
    buffers: [{ byteLength: binary.byteLength }],
    bufferViews: [
      { buffer: 0, byteOffset: 0, byteLength: localPositions.byteLength, target: 34962 },
      { buffer: 0, byteOffset: localPositions.byteLength, byteLength: normals.byteLength, target: 34962 },
    ],
    accessors: [
      { bufferView: 0, componentType: 5126, count: 6, type: 'VEC3', min: localMin, max: localMax },
      { bufferView: 1, componentType: 5126, count: 6, type: 'VEC3' },
    ],
  };
  const json = new TextEncoder().encode(JSON.stringify(document));
  const jsonLength = (json.byteLength + 3) & ~3;
  const totalLength = 12 + 8 + jsonLength + 8 + binary.byteLength;
  const glb = new Uint8Array(totalLength);
  const view = new DataView(glb.buffer);
  view.setUint32(0, 0x46546c67, true);
  view.setUint32(4, 2, true);
  view.setUint32(8, totalLength, true);
  view.setUint32(12, jsonLength, true);
  view.setUint32(16, 0x4e4f534a, true);
  glb.fill(0x20, 20, 20 + jsonLength);
  glb.set(json, 20);
  const binHeader = 20 + jsonLength;
  view.setUint32(binHeader, binary.byteLength, true);
  view.setUint32(binHeader + 4, 0x004e4942, true);
  glb.set(binary, binHeader + 8);
  return glb;
}

function transformPoint(matrix: ArrayLike<number>, p: CascadedShadowVec3): CascadedShadowVec3 {
  return [
    matrix[0]! * p[0] + matrix[4]! * p[1] + matrix[8]! * p[2] + matrix[12]!,
    matrix[1]! * p[0] + matrix[5]! * p[1] + matrix[9]! * p[2] + matrix[13]!,
    matrix[2]! * p[0] + matrix[6]! * p[1] + matrix[10]! * p[2] + matrix[14]!,
  ];
}

async function readPixel(device: GPUDevice, texture: GPUTexture): Promise<Uint8Array> {
  const buffer = device.createBuffer({ size: 256, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  try {
    const encoder = device.createCommandEncoder({ label: 'controller caster receiver readback' });
    encoder.copyTextureToBuffer({ texture }, { buffer, bytesPerRow: 256, rowsPerImage: 1 }, [1, 1, 1]);
    device.queue.submit([encoder.finish()]);
    await buffer.mapAsync(GPUMapMode.READ);
    return new Uint8Array(buffer.getMappedRange()).slice(0, 4);
  } finally {
    if (buffer.mapState === 'mapped') buffer.unmap();
    buffer.destroy();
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
  let casterBuffer: GPUBuffer | undefined;
  let emptyBuffer: GPUBuffer | undefined;
  let matrixBuffer: GPUBuffer | undefined;
  let probeBuffer: GPUBuffer | undefined;
  let receiverGroup: GPUBindGroup | undefined;
  let receiverPipeline: GPURenderPipeline | undefined;
  let output: GPUTexture | undefined;
  try {
    const receiverWorld: CascadedShadowVec3 = [0, 0, -4];
    const fitSeed = (await import('../src/terra/lighting/shadows/cascaded-shadow.ts')).fitPerspectiveCascadeToDirectionalLight(
      camera, rayDirection, { width: MAP_SIZE, height: MAP_SIZE, nearDistance: 1, farDistance: 10 },
    );
    const loaded = parseStaticSceneGLB(buildCasterGlb(fitSeed, receiverWorld));
    const bounds = deriveViewerCsmWorldCasterBounds(loaded);
    assert(bounds.status === 'ready', 'GLB caster bounds unavailable: ' + (bounds.status === 'fallback' ? bounds.reason : ''));
    if (bounds.status !== 'ready') return;
    assert(bounds.records.length === 1, 'GLB should produce one default-OPAQUE bound');

    const instance = loaded.scene.meshInstances[0]!;
    const primitive = loaded.primitives[0]!;
    const worldPositions = new Float32Array(primitive.positions.length);
    let visibleCasterVertices = 0;
    for (let vertex = 0; vertex < primitive.positions.length / 3; vertex += 1) {
      const world = transformPoint(instance.node.worldMatrix, [
        primitive.positions[vertex * 3]!,
        primitive.positions[vertex * 3 + 1]!,
        primitive.positions[vertex * 3 + 2]!,
      ]);
      worldPositions.set(world, vertex * 3);
      const record = bounds.records[0]!;
      for (let axis = 0; axis < 3; axis += 1) {
        assert(world[axis] >= record.min[axis]! - 0.0001 && world[axis] <= record.max[axis]! + 0.0001,
          'adapter AABB must contain each transformed GLB vertex');
      }
      const viewDepth = -world[2];
      const halfExtent = viewDepth * Math.tan(camera.verticalFovRadians / 2);
      if (viewDepth >= camera.nearDistance && viewDepth <= camera.farDistance &&
          Math.abs(world[0]) <= halfExtent && Math.abs(world[1]) <= halfExtent) visibleCasterVertices += 1;
    }
    assert(visibleCasterVertices === 0, 'all GLB caster vertices must be outside the camera frustum');

    casterBuffer = device.createBuffer({
      label: 'controller GLB off-camera world vertices',
      size: worldPositions.byteLength,
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    });
    emptyBuffer = device.createBuffer({
      label: 'empty controller CSM caster buffer',
      size: 12,
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(casterBuffer, 0, worldPositions.buffer as ArrayBuffer,
      worldPositions.byteOffset, worldPositions.byteLength);

    controller = await createViewerCascadedShadowController(device, {
      width: MAP_SIZE,
      height: MAP_SIZE,
      cascadeCount: 1,
      logarithmicBlend: 0,
      lightDepthPadding: 0,
    });
    controller.setEnabled(true);
    matrixBuffer = device.createBuffer({ size: 64, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    probeBuffer = device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(probeBuffer, 0, new Float32Array([
      ...receiverWorld, 1, -receiverWorld[2], camera.farDistance, 0.0001, 0,
    ]));
    const receiverLayout = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform', minBindingSize: 64 } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform', minBindingSize: 32 } },
      ],
    });
    const module = device.createShaderModule({
      label: 'controller hook receiver shader',
      code: [
        'struct Probe { world: vec4<f32>, viewDepth: f32, splitFar: f32, bias: f32, pad: f32 };',
        '@group(1) @binding(0) var<uniform> shadowMatrix: mat4x4<f32>;',
        '@group(1) @binding(1) var<uniform> probe: Probe;',
        'struct Out { @builtin(position) position: vec4<f32> };',
        '@vertex fn vs(@builtin(vertex_index) index: u32) -> Out {',
        '  var p = array<vec2<f32>, 3>(vec2<f32>(-1.0,-1.0), vec2<f32>(3.0,-1.0), vec2<f32>(-1.0,3.0));',
        '  var out: Out; out.position = vec4<f32>(p[index], 0.0, 1.0); return out;',
        '}',
        cascadedDirectionalShadowWgsl(1),
        '@fragment fn fs() -> @location(0) vec4<f32> {',
        '  let depths = array<f32, 1>(probe.splitFar);',
        '  let clips = array<vec4<f32>, 1>(shadowMatrix * probe.world);',
        '  let visibility = terraCascadedDirectionalShadow(probe.viewDepth, depths, clips, probe.bias);',
        '  return vec4<f32>(visibility, visibility, visibility, 1.0);',
        '}',
      ].join('\n'),
    });
    const info = await module.getCompilationInfo();
    const errors = info.messages.filter(message => message.type === 'error');
    assert(errors.length === 0, 'receiver WGSL compilation failed: ' + errors.map(item => item.message).join(' | '));

    const pipelineLayout = device.createPipelineLayout({
      bindGroupLayouts: [controller.receiverBindGroupLayout!, receiverLayout],
    });
    device.pushErrorScope('validation');
    receiverPipeline = device.createRenderPipeline({
      label: 'controller hook receiver pipeline',
      layout: pipelineLayout,
      vertex: { module, entryPoint: 'vs' },
      fragment: { module, entryPoint: 'fs', targets: [{ format: 'rgba8unorm' }] },
      primitive: { topology: 'triangle-list' },
    });
    const pipelineError = await device.popErrorScope();
    assert(pipelineError === null, 'receiver pipeline invalid: ' + (pipelineError?.message ?? ''));
    receiverGroup = device.createBindGroup({
      layout: receiverLayout,
      entries: [
        { binding: 0, resource: { buffer: matrixBuffer, size: 64 } },
        { binding: 1, resource: { buffer: probeBuffer, size: 32 } },
      ],
    });
    output = device.createTexture({
      label: 'controller hook receiver output',
      size: [1, 1],
      format: 'rgba8unorm',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
    });

    const casterBatch: ViewerCsmCasterBatch = {
      positions: casterBuffer,
      vertexCount: worldPositions.length / 3,
      casterCount: 1,
    };
    const emptyBatch: ViewerCsmCasterBatch = {
      positions: emptyBuffer,
      vertexCount: 0,
      casterCount: 0,
    };
    const encodeReceiver = (encoder: GPUCommandEncoder, plan: ViewerCsmFramePlan) => {
      const matrix = plan.fits[0]!.lightViewProjection;
      device.queue.writeBuffer(matrixBuffer!, 0, matrix.buffer as ArrayBuffer, matrix.byteOffset, matrix.byteLength);
      const pass = encoder.beginRenderPass({
        colorAttachments: [{
          view: output!.createView(), loadOp: 'clear', storeOp: 'store',
          clearValue: { r: 0, g: 0, b: 0, a: 1 },
        }],
      });
      pass.setPipeline(receiverPipeline!);
      pass.setBindGroup(0, plan.receiverBindGroup);
      pass.setBindGroup(1, receiverGroup!);
      pass.draw(3);
      pass.end();
    };
    const baselinePlan = controller.submitFrame(camera, rayDirection, casterBatch, encodeReceiver)!;
    assert(baselinePlan.casterBoundsStatus === 'not-requested', 'baseline should not request expansion');
    const baselineMatrices = baselinePlan.fits.map(fit => fit.lightViewProjection.slice());

    const expandedPlan = controller.submitFrame(camera, rayDirection, casterBatch, encodeReceiver, bounds.records)!;
    assert(expandedPlan.casterBoundsStatus === 'applied', 'valid adapter bounds should be applied');
    assert(expandedPlan.fits[0]!.lightSpaceBounds.minDepth < baselinePlan.fits[0]!.lightSpaceBounds.minDepth,
      'off-camera GLB caster must extend the camera-only depth fit');
    assert(expandedPlan.fits.every(fit => fit.lightViewProjection.length === 16), 'receiver plan should carry fitted matrices');
    const shadowed = await readPixel(device, output!);
    assert(shadowed[0] <= 8, 'controller optional bounds must create the off-camera shadow; got ' + Array.from(shadowed));

    const litPlan = controller.submitFrame(camera, rayDirection, emptyBatch, encodeReceiver, bounds.records)!;
    assert(litPlan.casterBoundsStatus === 'applied', 'empty caster control still uses valid expanded bounds');
    const lit = await readPixel(device, output!);
    assert(lit[0] >= 247, 'empty caster control should remain lit; got ' + Array.from(lit));

    const tooMany = Array.from({ length: TERRA_CSM_MAX_CASTER_AABBS_PER_EXPANSION + 1 }, () => bounds.records[0]!);
    const fallbackPlan = controller.submitFrame(camera, rayDirection, emptyBatch, encodeReceiver, tooMany)!;
    assert(fallbackPlan.casterBoundsStatus === 'baseline-fallback', 'over-limit bounds should report baseline fallback');
    assert(JSON.stringify(fallbackPlan.fits.map(fit => Array.from(fit.lightViewProjection))) ===
      JSON.stringify(baselineMatrices.map(matrix => Array.from(matrix))),
    'baseline-fallback must use the same unexpanded matrices as no bounds');
    assert(/4096-item/.test(fallbackPlan.casterBoundsFallbackReason ?? ''),
      'fallback should report the bounded AABB list reason');
    const fallbackPixel = await readPixel(device, output!);
    assert(fallbackPixel[0] >= 247, 'empty baseline-fallback frame should remain lit');

    assert(uncaptured.length === 0, 'uncaptured WebGPU error: ' + (uncaptured[0]?.message ?? ''));
    result.textContent = JSON.stringify({
      status: 'PASS',
      controllerCasterBoundsStatus: [baselinePlan.casterBoundsStatus, expandedPlan.casterBoundsStatus, litPlan.casterBoundsStatus, fallbackPlan.casterBoundsStatus],
      cameraVisibleCasterVertices: visibleCasterVertices,
      worldBounds: bounds.records,
      originalLightSpaceBounds: baselinePlan.fits[0]!.lightSpaceBounds,
      expandedLightSpaceBounds: expandedPlan.fits[0]!.lightSpaceBounds,
      depthAndReceiverMatrix: Array.from(expandedPlan.fits[0]!.lightViewProjection),
      shadowedReceiverRgba: Array.from(shadowed),
      litReceiverRgba: Array.from(lit),
      baselineFallbackReason: fallbackPlan.casterBoundsFallbackReason,
      baselineFallbackReceiverRgba: Array.from(fallbackPixel),
      limitations: [
        'Standalone controller fixture; no viewer integration.',
        'Synthetic static OPAQUE GLB only. MASK/BLEND, animation, skinning and morphing require caller fallback.',
        'AABB overlap is conservative and does not promise per-pixel caster filtering.',
        'Baseline-fallback preserves unexpanded controller fits and is not a shadow-coverage guarantee.',
        'Directional rays travel along lightDirection; this fixture uses +X/-Z.',
      ],
    }, null, 2);
  } finally {
    output?.destroy();
    matrixBuffer?.destroy();
    probeBuffer?.destroy();
    casterBuffer?.destroy();
    emptyBuffer?.destroy();
    controller?.dispose();
    device.destroy();
  }
}

run().catch(error => {
  result.textContent = 'FAIL: ' + (error instanceof Error ? error.stack : String(error));
});
