import {
  fitPerspectiveCascadeToDirectionalLight,
  type CascadedShadowFit,
  type CascadedShadowVec3,
  type PerspectiveShadowCamera,
} from '../src/terra/lighting/shadows/cascaded-shadow.ts';
import { expandCascadeForCasterAabbs } from '../src/terra/lighting/shadows/cascaded-shadow-caster-expansion.ts';
import { createCascadedDirectionalShadowMaps, cascadedDirectionalShadowWgsl } from '../src/terra/lighting/shadows/cascaded-shadow-gpu.ts';
import { parseStaticSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';
import { deriveViewerCsmWorldCasterBounds } from '../src/terra/viewer/lighting/viewer-cascaded-shadow-caster-bounds.ts';

const result = document.querySelector<HTMLPreElement>('#result')!;
const MAP_SIZE = 64;
const camera: PerspectiveShadowCamera = {
  position: [0, 0, 0], forward: [0, 0, -1], up: [0, 1, 0],
  verticalFovRadians: Math.PI / 3, aspect: 1, nearDistance: 1, farDistance: 10,
};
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
    asset: { version: '2.0', generator: 'Terra self-authored CSM caster fixture' },
    scene: 0,
    scenes: [{ nodes: [0] }],
    nodes: [{ mesh: 0, translation: [...nodeTranslation], name: 'off-camera OPAQUE caster' }],
    meshes: [{
      primitives: [{
        attributes: { POSITION: 0, NORMAL: 1 },
        mode: 4,
      }],
    }],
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
    const encoder = device.createCommandEncoder({ label: 'GLB caster shadow pixel readback' });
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
  if (!navigator.gpu) throw new Error('WebGPU is unavailable');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('No WebGPU adapter');
  const device = await adapter.requestDevice();
  const uncaptured: GPUError[] = [];
  device.addEventListener('uncapturederror', event => uncaptured.push((event as GPUUncapturedErrorEvent).error));

  let shadows: Awaited<ReturnType<typeof createCascadedDirectionalShadowMaps>> | undefined;
  let casterBuffer: GPUBuffer | undefined;
  let emptyBuffer: GPUBuffer | undefined;
  let matrixBuffer: GPUBuffer | undefined;
  let probeBuffer: GPUBuffer | undefined;
  let output: GPUTexture | undefined;
  let receiverPipeline: GPURenderPipeline | undefined;
  let receiverGroup: GPUBindGroup | undefined;
  let receiverLayout: GPUBindGroupLayout | undefined;
  try {
    // Shadow rays travel +X/-Z. The GLB rectangle is behind and left of the
    // camera frustum while a ray through its footprint reaches the visible probe.
    const fit = fitPerspectiveCascadeToDirectionalLight(camera, [1, 0, -1], {
      width: MAP_SIZE, height: MAP_SIZE, nearDistance: 1, farDistance: 10,
    });
    const receiverWorld: CascadedShadowVec3 = [0, 0, -4];
    const loaded = parseStaticSceneGLB(buildCasterGlb(fit, receiverWorld));
    assert(loaded.scene.meshInstances.length === 1 && loaded.primitives.length === 1,
      'fixture GLB must load one selected mesh instance and one primitive');
    const boundsResult = deriveViewerCsmWorldCasterBounds(loaded);
    assert(boundsResult.status === 'ready',
      'GLB caster bounds must be supported: ' + (boundsResult.status === 'fallback' ? boundsResult.reason : ''));
    if (boundsResult.status !== 'ready') return;
    assert(boundsResult.records.length === 1, 'default glTF material mode should produce one OPAQUE caster bound');

    const instance = loaded.scene.meshInstances[0]!;
    const sourcePrimitive = loaded.primitives[0]!;
    const worldPositions = new Float32Array(sourcePrimitive.positions.length);
    let cameraVisibleVertices = 0;
    const tanHalfFov = Math.tan(camera.verticalFovRadians * 0.5);
    for (let vertex = 0; vertex < sourcePrimitive.positions.length / 3; vertex += 1) {
      const local: CascadedShadowVec3 = [
        sourcePrimitive.positions[vertex * 3]!,
        sourcePrimitive.positions[vertex * 3 + 1]!,
        sourcePrimitive.positions[vertex * 3 + 2]!,
      ];
      const world = transformPoint(instance.node.worldMatrix, local);
      worldPositions.set(world, vertex * 3);
      const bound = boundsResult.records[0]!;
      for (let axis = 0; axis < 3; axis += 1) {
        assert(world[axis] >= bound.min[axis]! - 0.0001 && world[axis] <= bound.max[axis]! + 0.0001,
          'transformed GLB vertex must be enclosed by adapter world AABB');
      }
      const viewDepth = -world[2];
      const halfExtent = viewDepth * tanHalfFov;
      if (viewDepth >= camera.nearDistance && viewDepth <= camera.farDistance &&
          Math.abs(world[0]) <= halfExtent && Math.abs(world[1]) <= halfExtent) cameraVisibleVertices += 1;
    }
    assert(cameraVisibleVertices === 0, 'all transformed GLB caster vertices must lie outside camera frustum');

    const expanded = expandCascadeForCasterAabbs(fit, boundsResult.records);
    assert(expanded.includedCasterIndices.length === 1 && expanded.expanded,
      'GLB bounds must be selected by shadow-ray overlap and expand the camera cascade');
    assert(expanded.fit.lightSpaceBounds.minX < fit.lightSpaceBounds.minX ||
      expanded.fit.lightSpaceBounds.maxX > fit.lightSpaceBounds.maxX,
    'expanded fit must include the GLB caster light-space extent');

    casterBuffer = device.createBuffer({
      label: 'GLB world-space off-camera caster',
      size: worldPositions.byteLength,
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    });
    emptyBuffer = device.createBuffer({
      label: 'empty caster for lit control',
      size: 12,
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(casterBuffer, 0, worldPositions.buffer as ArrayBuffer,
      worldPositions.byteOffset, worldPositions.byteLength);
    shadows = await createCascadedDirectionalShadowMaps(device, {
      width: MAP_SIZE, height: MAP_SIZE, cascadeCount: 1,
    });
    shadows.renderCastersAndSubmit(
      [{ positions: casterBuffer, vertexCount: worldPositions.length / 3 }],
      [expanded.fit.lightViewProjection],
    );

    receiverLayout = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform', minBindingSize: 64 } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform', minBindingSize: 32 } },
      ],
    });
    matrixBuffer = device.createBuffer({ size: 64, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const matrix = expanded.fit.lightViewProjection;
    device.queue.writeBuffer(matrixBuffer, 0, matrix.buffer as ArrayBuffer, matrix.byteOffset, matrix.byteLength);
    probeBuffer = device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const receiverViewDepth = -receiverWorld[2];
    device.queue.writeBuffer(probeBuffer, 0, new Float32Array([
      ...receiverWorld, 1, receiverViewDepth, camera.farDistance, 0.0001, 0,
    ]));
    const module = device.createShaderModule({
      label: 'GLB caster receiver probe',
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
    const shaderErrors = info.messages.filter(message => message.type === 'error');
    assert(shaderErrors.length === 0, 'receiver shader compilation failed: ' + shaderErrors.map(item => item.message).join(' | '));
    const pipelineLayout = device.createPipelineLayout({
      bindGroupLayouts: [shadows.receiverBindGroupLayout, receiverLayout],
    });
    device.pushErrorScope('validation');
    receiverPipeline = device.createRenderPipeline({
      label: 'GLB caster receiver pipeline',
      layout: pipelineLayout,
      vertex: { module, entryPoint: 'vs' },
      fragment: { module, entryPoint: 'fs', targets: [{ format: 'rgba8unorm' }] },
      primitive: { topology: 'triangle-list' },
    });
    const pipelineError = await device.popErrorScope();
    assert(pipelineError === null, 'receiver pipeline validation failed: ' + (pipelineError?.message ?? ''));
    receiverGroup = device.createBindGroup({
      layout: receiverLayout,
      entries: [
        { binding: 0, resource: { buffer: matrixBuffer, size: 64 } },
        { binding: 1, resource: { buffer: probeBuffer, size: 32 } },
      ],
    });
    output = device.createTexture({
      label: 'GLB caster receiver pixel',
      size: [1, 1],
      format: 'rgba8unorm',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
    });
    const renderReceiver = async (): Promise<Uint8Array> => {
      const encoder = device.createCommandEncoder({ label: 'GLB caster receiver render' });
      const pass = encoder.beginRenderPass({
        colorAttachments: [{
          view: output!.createView(), loadOp: 'clear', storeOp: 'store',
          clearValue: { r: 0, g: 0, b: 0, a: 1 },
        }],
      });
      pass.setPipeline(receiverPipeline!);
      pass.setBindGroup(0, shadows!.receiverBindGroup);
      pass.setBindGroup(1, receiverGroup!);
      pass.draw(3);
      pass.end();
      device.queue.submit([encoder.finish()]);
      return readPixel(device, output!);
    };
    const shadowed = await renderReceiver();
    shadows.renderCastersAndSubmit([{ positions: emptyBuffer, vertexCount: 0 }], [expanded.fit.lightViewProjection]);
    const litControl = await renderReceiver();
    assert(shadowed[0] <= 8, 'off-camera GLB caster should shadow visible receiver; got ' + Array.from(shadowed));
    assert(litControl[0] >= 247, 'empty caster pass should leave receiver lit; got ' + Array.from(litControl));
    assert(uncaptured.length === 0, 'uncaptured WebGPU error: ' + (uncaptured[0]?.message ?? ''));

    result.textContent = JSON.stringify({
      status: 'PASS',
      selectedMeshInstances: loaded.scene.meshInstances.length,
      opaqueBounds: boundsResult.records,
      cameraVisibleCasterVertices: cameraVisibleVertices,
      originalLightBounds: fit.lightSpaceBounds,
      expandedLightBounds: expanded.fit.lightSpaceBounds,
      lightRayDirection: fit.lightDirection,
      receiverWorld,
      shadowedReceiverRgba: Array.from(shadowed),
      litControlRgba: Array.from(litControl),
      limitations: [
        'Synthetic self-authored GLB and standalone GPU CSM helper; no viewer integration.',
        'Only OPAQUE static geometry; MASK/BLEND and animated poses require caller fallback.',
        'The ray convention is fit.lightDirection (travel from light into scene).',
        'AABB overlap is conservative, not per-pixel visibility; off-camera bounds require scene completeness.',
      ],
    }, null, 2);
  } finally {
    output?.destroy();
    matrixBuffer?.destroy();
    probeBuffer?.destroy();
    casterBuffer?.destroy();
    emptyBuffer?.destroy();
    shadows?.destroy();
    device.destroy();
  }
}

run().catch(error => {
  result.textContent = 'FAIL: ' + (error instanceof Error ? error.stack : String(error));
});
