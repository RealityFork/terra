import { createViewerCsmOffCameraCasterSampleGlb, VIEWER_CSM_OFF_CAMERA_SAMPLE_LIGHT_RAY, VIEWER_CSM_OFF_CAMERA_SAMPLE_PRESET } from './support/terra/viewer/viewer-csm-off-camera-sample.ts';
import { createViewerCascadedShadowController, type ViewerCsmFramePlan } from '../src/terra/viewer/lighting/viewer-cascaded-shadow-controller.ts';
import { prepareViewerCsmCasters, uploadViewerCsmCasters } from '../src/terra/viewer/lighting/viewer-csm-casters.ts';
import { deriveViewerCsmWorldCasterBounds } from '../src/terra/viewer/lighting/viewer-cascaded-shadow-caster-bounds.ts';
import { parseStaticSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';
import { cascadedDirectionalShadowWgsl } from '../src/terra/lighting/shadows/cascaded-shadow-gpu.ts';

const result = document.querySelector<HTMLPreElement>('#result')!;

const WIDTH = 320;
const HEIGHT = 180;
const MAP_SIZE = 512;
const CAMERA = VIEWER_CSM_OFF_CAMERA_SAMPLE_PRESET.camera;

function assert(condition: boolean, message: string): asserts condition {
  if (!condition) throw new Error(message);
}

function worldPoint(matrix: ArrayLike<number>, p: readonly [number, number, number]): [number, number, number] {
  const x = p[0], y = p[1], z = p[2];
  return [
    matrix[0]! * x + matrix[4]! * y + matrix[8]! * z + matrix[12]!,
    matrix[1]! * x + matrix[5]! * y + matrix[9]! * z + matrix[13]!,
    matrix[2]! * x + matrix[6]! * y + matrix[10]! * z + matrix[14]!,
  ];
}

function triangleWorldPositions(instance: { node: { worldMatrix: ArrayLike<number> } }, primitive: { positions: Float32Array; indices: Uint32Array }): Float32Array {
  const output = new Float32Array(primitive.indices.length * 3);
  for (let i = 0; i < primitive.indices.length; i += 1) {
    const source = primitive.indices[i]! * 3;
    output.set(worldPoint(instance.node.worldMatrix, [primitive.positions[source]!, primitive.positions[source + 1]!, primitive.positions[source + 2]!]), i * 3);
  }
  return output;
}

function cameraMatrices(): { view: Float32Array; viewProjection: Float32Array } {
  const eye = CAMERA.position;
  const forward = CAMERA.forward;
  const upInput = CAMERA.up;
  const rightRaw: [number, number, number] = [
    forward[1] * upInput[2] - forward[2] * upInput[1],
    forward[2] * upInput[0] - forward[0] * upInput[2],
    forward[0] * upInput[1] - forward[1] * upInput[0],
  ];
  const rightLength = Math.hypot(...rightRaw);
  const right = rightRaw.map(value => value / rightLength) as [number, number, number];
  const up: [number, number, number] = [
    right[1] * forward[2] - right[2] * forward[1],
    right[2] * forward[0] - right[0] * forward[2],
    right[0] * forward[1] - right[1] * forward[0],
  ];
  const dot = (a: readonly number[], b: readonly number[]) => a[0]! * b[0]! + a[1]! * b[1]! + a[2]! * b[2]!;
  const view = new Float32Array([
    right[0], up[0], -forward[0], 0,
    right[1], up[1], -forward[1], 0,
    right[2], up[2], -forward[2], 0,
    -dot(right, eye), -dot(up, eye), dot(forward, eye), 1,
  ]);
  const f = 1 / Math.tan(CAMERA.verticalFovRadians / 2);
  const near = CAMERA.nearDistance, far = CAMERA.farDistance;
  const projection = new Float32Array([
    f / CAMERA.aspect, 0, 0, 0,
    0, f, 0, 0,
    0, 0, far / (near - far), -1,
    0, 0, far * near / (near - far), 0,
  ]);
  const viewProjection = new Float32Array(16);
  for (let column = 0; column < 4; column += 1) {
    for (let row = 0; row < 4; row += 1) {
      let value = 0;
      for (let k = 0; k < 4; k += 1) value += projection[k * 4 + row]! * view[column * 4 + k]!;
      viewProjection[column * 4 + row] = value;
    }
  }
  return { view, viewProjection };
}

function projectPixel(viewProjection: ArrayLike<number>, point: readonly [number, number, number]): [number, number] {
  const clip = [
    viewProjection[0]! * point[0] + viewProjection[4]! * point[1] + viewProjection[8]! * point[2] + viewProjection[12]!,
    viewProjection[1]! * point[0] + viewProjection[5]! * point[1] + viewProjection[9]! * point[2] + viewProjection[13]!,
    viewProjection[2]! * point[0] + viewProjection[6]! * point[1] + viewProjection[10]! * point[2] + viewProjection[14]!,
    viewProjection[3]! * point[0] + viewProjection[7]! * point[1] + viewProjection[11]! * point[2] + viewProjection[15]!,
  ];
  assert(clip[3]! > 0, 'probe point must be in front of the camera');
  const x = (clip[0]! / clip[3]! * 0.5 + 0.5) * WIDTH;
  const y = (0.5 - clip[1]! / clip[3]! * 0.5) * HEIGHT;
  assert(x >= 0 && x < WIDTH && y >= 0 && y < HEIGHT, 'probe point must project inside the receiver target');
  return [Math.floor(x), Math.floor(y)];
}

async function readPixels(device: GPUDevice, texture: GPUTexture): Promise<Uint8Array> {
  const rowBytes = WIDTH * 4;
  const bytesPerRow = Math.ceil(rowBytes / 256) * 256;
  const readback = device.createBuffer({
    label: 'off-camera CSM sample receiver readback',
    size: bytesPerRow * HEIGHT,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  try {
    const encoder = device.createCommandEncoder({ label: 'off-camera CSM sample readback copy' });
    encoder.copyTextureToBuffer({ texture }, { buffer: readback, bytesPerRow, rowsPerImage: HEIGHT }, [WIDTH, HEIGHT, 1]);
    device.queue.submit([encoder.finish()]);
    await readback.mapAsync(GPUMapMode.READ);
    return new Uint8Array(readback.getMappedRange()).slice();
  } finally {
    if (readback.mapState === 'mapped') readback.unmap();
    readback.destroy();
  }
}

function pixelAt(bytes: Uint8Array, x: number, y: number): number[] {
  const rowBytes = Math.ceil(WIDTH * 4 / 256) * 256;
  const offset = y * rowBytes + x * 4;
  return Array.from(bytes.subarray(offset, offset + 4));
}

async function run(): Promise<void> {
  if (!navigator.gpu) throw new Error('WebGPU is unavailable');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('No WebGPU adapter');
  const device = await adapter.requestDevice();
  const uncaptured: GPUError[] = [];
  device.addEventListener('uncapturederror', event => uncaptured.push((event as GPUUncapturedErrorEvent).error));

  let controller: Awaited<ReturnType<typeof createViewerCascadedShadowController>> | undefined;
  let casterBuffer: GPUBuffer | undefined;
  let cubeOnlyBuffer: GPUBuffer | undefined;
  let groundOnlyBuffer: GPUBuffer | undefined;
  let emptyCasterBuffer: GPUBuffer | undefined;
  let receiverPositionBuffer: GPUBuffer | undefined;
  let receiverIndexBuffer: GPUBuffer | undefined;
  let sceneUniform: GPUBuffer | undefined;
  let receiverGroup: GPUBindGroup | undefined;
  let pipeline: GPURenderPipeline | undefined;
  let output: GPUTexture | undefined;

  try {
    const parsed = parseStaticSceneGLB(createViewerCsmOffCameraCasterSampleGlb());
    assert(parsed.scene.meshInstances.length === 2 && parsed.primitives.length === 2,
      'generated GLB must contain the receiver and one off-camera caster');
    assert(parsed.materials.every(material => material.alphaMode === 'OPAQUE'),
      'the fixture sample is expected to contain only OPAQUE materials');

    const prepared = prepareViewerCsmCasters(parsed);
    const bounds = deriveViewerCsmWorldCasterBounds(parsed);
    assert(bounds.status === 'ready', 'generated GLB bounds unavailable: ' + (bounds.status === 'fallback' ? bounds.reason : ''));
    if (bounds.status !== 'ready') return;
    assert(bounds.records.length === 2, 'both generated GLB OPAQUE instances should have world bounds');
    assert(prepared.casterCount === 2 && prepared.vertexCount > 0,
      'controller caster buffer should contain both transformed OPAQUE instances');
    const casterInstance = parsed.scene.meshInstances[1]!;
    const casterPrimitive = parsed.primitives.find(item => item.meshIndex === casterInstance.meshIndex)!;
    let inCameraFrustum = 0;
    for (let offset = 0; offset < casterPrimitive.positions.length; offset += 3) {
      const p = worldPoint(casterInstance.node.worldMatrix, [
        casterPrimitive.positions[offset]!,
        casterPrimitive.positions[offset + 1]!,
        casterPrimitive.positions[offset + 2]!,
      ]);
      const relative: [number, number, number] = [
        p[0] - CAMERA.position[0],
        p[1] - CAMERA.position[1],
        p[2] - CAMERA.position[2],
      ];
      const depth = relative[0] * CAMERA.forward[0] + relative[1] * CAMERA.forward[1] + relative[2] * CAMERA.forward[2];
      if (depth < CAMERA.nearDistance || depth > CAMERA.farDistance) continue;
      const right = [CAMERA.forward[1] * CAMERA.up[2] - CAMERA.forward[2] * CAMERA.up[1],
        CAMERA.forward[2] * CAMERA.up[0] - CAMERA.forward[0] * CAMERA.up[2],
        CAMERA.forward[0] * CAMERA.up[1] - CAMERA.forward[1] * CAMERA.up[0]];
      const rightLength = Math.hypot(right[0]!, right[1]!, right[2]!);
      const horizontal = (relative[0] * right[0]! + relative[1] * right[1]! + relative[2] * right[2]!) / rightLength;
      const vertical = relative[0] * CAMERA.up[0] + relative[1] * CAMERA.up[1] + relative[2] * CAMERA.up[2];
      const halfHeight = depth * Math.tan(CAMERA.verticalFovRadians / 2);
      if (Math.abs(horizontal) <= halfHeight * CAMERA.aspect && Math.abs(vertical) <= halfHeight) inCameraFrustum += 1;
    }
    assert(inCameraFrustum === 0, 'all caster vertices must be outside the fixed preset camera frustum');

    const receiverInstance = parsed.scene.meshInstances[0]!;
    const receiverPrimitive = parsed.primitives.find(item => item.meshIndex === receiverInstance.meshIndex)!;
    const cubeOnlyPositions = triangleWorldPositions(casterInstance, casterPrimitive);
    const groundOnlyPositions = triangleWorldPositions(receiverInstance, receiverPrimitive);
    const receiverPositions = new Float32Array(receiverPrimitive.positions.length);
    for (let offset = 0; offset < receiverPrimitive.positions.length; offset += 3) {
      receiverPositions.set(worldPoint(receiverInstance.node.worldMatrix, [
        receiverPrimitive.positions[offset]!,
        receiverPrimitive.positions[offset + 1]!,
        receiverPrimitive.positions[offset + 2]!,
      ]), offset);
    }
    const camera = cameraMatrices();

    controller = await createViewerCascadedShadowController(device, {
      width: MAP_SIZE,
      height: MAP_SIZE,
      cascadeCount: 1,
      depthBias: 2,
      depthBiasSlopeScale: 1.5,
      logarithmicBlend: 0,
      lightDepthPadding: 1,
    });
    controller.setEnabled(true);
    casterBuffer = await uploadViewerCsmCasters(device, prepared);
    cubeOnlyBuffer = device.createBuffer({
      label: 'generated GLB cube-only CSM caster vertices',
      size: cubeOnlyPositions.byteLength,
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(cubeOnlyBuffer, 0, cubeOnlyPositions.buffer as ArrayBuffer,
      cubeOnlyPositions.byteOffset, cubeOnlyPositions.byteLength);
    groundOnlyBuffer = device.createBuffer({
      label: 'generated GLB ground-only CSM caster vertices',
      size: groundOnlyPositions.byteLength,
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(groundOnlyBuffer, 0, groundOnlyPositions.buffer as ArrayBuffer,
      groundOnlyPositions.byteOffset, groundOnlyPositions.byteLength);
    emptyCasterBuffer = device.createBuffer({
      label: 'empty caster placeholder for ground-only control',
      size: 12,
      usage: GPUBufferUsage.VERTEX,
    });
    receiverPositionBuffer = device.createBuffer({
      label: 'generated GLB receiver world positions',
      size: receiverPositions.byteLength,
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(receiverPositionBuffer, 0, receiverPositions);
    receiverIndexBuffer = device.createBuffer({
      label: 'generated GLB receiver triangle indices',
      size: receiverPrimitive.indices.byteLength,
      usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(receiverIndexBuffer, 0, receiverPrimitive.indices.buffer as ArrayBuffer,
      receiverPrimitive.indices.byteOffset, receiverPrimitive.indices.byteLength);

    sceneUniform = device.createBuffer({
      label: 'off-camera CSM receiver frame uniforms',
      size: 208,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    const receiverLayout = device.createBindGroupLayout({
      label: 'off-camera sample receiver uniform layout',
      entries: [{
        binding: 0,
        visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT,
        buffer: { type: 'uniform', minBindingSize: 208 },
      }],
    });

    const shader = device.createShaderModule({
      label: 'generated GLB receiver CSM shader',
      code: [
        'struct Scene {',
        '  viewProjection: mat4x4<f32>,',
        '  view: mat4x4<f32>,',
        '  shadowViewProjection: mat4x4<f32>,',
        '  splitFar: f32,',
        '  receiverBias: f32,',
        '  padding: vec2<f32>,',
        '};',
        '@group(1) @binding(0) var<uniform> scene: Scene;',
        'struct VertexOut {',
        '  @builtin(position) position: vec4<f32>,',
        '  @location(0) worldPosition: vec3<f32>,',
        '  @location(1) viewDepth: f32,',
        '};',
        '@vertex fn vs(@location(0) worldPosition: vec3<f32>) -> VertexOut {',
        '  var out: VertexOut;',
        '  let world = vec4<f32>(worldPosition, 1.0);',
        '  out.position = scene.viewProjection * world;',
        '  out.worldPosition = worldPosition;',
        '  out.viewDepth = -(scene.view * world).z;',
        '  return out;',
        '}',
        cascadedDirectionalShadowWgsl(1),
        '@fragment fn fs(input: VertexOut) -> @location(0) vec4<f32> {',
        '  let depths = array<f32, 1>(scene.splitFar);',
        '  let clips = array<vec4<f32>, 1>(scene.shadowViewProjection * vec4<f32>(input.worldPosition, 1.0));',
        '  let visibility = terraCascadedDirectionalShadow(input.viewDepth, depths, clips, scene.receiverBias);',
        '  return vec4<f32>(visibility, visibility, visibility, 1.0);',
        '}',
      ].join('\n'),
    });
    const compilation = await shader.getCompilationInfo();
    const shaderErrors = compilation.messages.filter(message => message.type === 'error');
    assert(shaderErrors.length === 0, 'receiver shader failed compilation: ' + shaderErrors.map(item => item.message).join(' | '));

    const pipelineLayout = device.createPipelineLayout({
      label: 'explicit generated GLB receiver pipeline layout',
      bindGroupLayouts: [controller.receiverBindGroupLayout!, receiverLayout],
    });
    device.pushErrorScope('validation');
    pipeline = device.createRenderPipeline({
      label: 'generated GLB CSM receiver pipeline',
      layout: pipelineLayout,
      vertex: {
        module: shader,
        entryPoint: 'vs',
        buffers: [{ arrayStride: 12, attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x3' }] }],
      },
      fragment: { module: shader, entryPoint: 'fs', targets: [{ format: 'rgba8unorm' }] },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
    });
    const pipelineError = await device.popErrorScope();
    assert(pipelineError === null, 'receiver pipeline validation failed: ' + (pipelineError?.message ?? ''));
    receiverGroup = device.createBindGroup({
      label: 'generated GLB receiver uniforms',
      layout: receiverLayout,
      entries: [{ binding: 0, resource: { buffer: sceneUniform, size: 208 } }],
    });
    output = device.createTexture({
      label: 'generated GLB receiver color target',
      size: [WIDTH, HEIGHT],
      format: 'rgba8unorm',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
    });

    const casterBatch = { positions: casterBuffer, vertexCount: prepared.vertexCount, casterCount: prepared.casterCount };
    const cubeOnlyBatch = { positions: cubeOnlyBuffer, vertexCount: cubeOnlyPositions.length / 3, casterCount: 1 };
    const groundOnlyCasterBatch = { positions: groundOnlyBuffer, vertexCount: groundOnlyPositions.length / 3, casterCount: 1 };
    const encodeReceiver = (encoder: GPUCommandEncoder, plan: ViewerCsmFramePlan): void => {
      const uniformData = new Float32Array(52);
      uniformData.set(camera.viewProjection, 0);
      uniformData.set(camera.view, 16);
      uniformData.set(plan.fits[0]!.lightViewProjection, 32);
      uniformData[48] = plan.farDepths[0]!;
      uniformData[49] = 0.001;
      device.queue.writeBuffer(sceneUniform!, 0, uniformData);

      const pass = encoder.beginRenderPass({
        colorAttachments: [{
          view: output!.createView(),
          loadOp: 'clear',
          storeOp: 'store',
          clearValue: { r: 0, g: 0, b: 0, a: 1 },
        }],
      });
      pass.setPipeline(pipeline!);
      pass.setBindGroup(0, plan.receiverBindGroup);
      pass.setBindGroup(1, receiverGroup!);
      pass.setVertexBuffer(0, receiverPositionBuffer!);
      pass.setIndexBuffer(receiverIndexBuffer!, 'uint32');
      pass.drawIndexed(receiverPrimitive.indices.length);
      pass.end();
    };

    const probePoints: Array<{ name: string; point: [number, number, number] }> = [
      { name: 'shadow-center', point: [...VIEWER_CSM_OFF_CAMERA_SAMPLE_PRESET.expectedShadowPoint] },
      { name: 'x-minus-10', point: [-10, 0, -10] },
      { name: 'x-minus-6', point: [-6, 0, -10] },
      { name: 'x-plus-6', point: [6, 0, -10] },
      { name: 'x-plus-10', point: [10, 0, -10] },
      { name: 'z-zero', point: [0, 0, 0] },
    ];
    const probePixels = probePoints.map(probe => ({ ...probe, pixel: projectPixel(camera.viewProjection, probe.point) }));
    const plan = controller.submitFrame(CAMERA, VIEWER_CSM_OFF_CAMERA_SAMPLE_LIGHT_RAY,
      casterBatch, encodeReceiver, bounds.records);
    assert(plan !== undefined && plan.casterBoundsStatus === 'applied', 'controller must apply valid GLB caster bounds');
    const allCasterPixels = await readPixels(device, output);
    const allCasterSamples = probePixels.map(probe => ({
      name: probe.name, world: probe.point, pixel: probe.pixel,
      rgba: pixelAt(allCasterPixels, probe.pixel[0], probe.pixel[1]),
    }));
    assert(allCasterSamples[0]!.rgba[0]! <= 32,
      'all-OPAQUE GLB batch should shadow the expected receiver; got ' + JSON.stringify(allCasterSamples));
    assert(allCasterSamples.slice(1).every(sample => sample.rgba[0]! >= 223),
      'all-OPAQUE GLB batch should keep separated controls lit at production bias; got ' + JSON.stringify(allCasterSamples));

    const cubePlan = controller.submitFrame(CAMERA, VIEWER_CSM_OFF_CAMERA_SAMPLE_LIGHT_RAY,
      cubeOnlyBatch, encodeReceiver, bounds.records);
    assert(cubePlan !== undefined && cubePlan.casterBoundsStatus === 'applied', 'cube-only frame must use the GLB-derived expanded fit');
    const cubePixels = await readPixels(device, output);
    const cubeSamples = probePixels.map(probe => ({
      name: probe.name, world: probe.point, pixel: probe.pixel,
      rgba: pixelAt(cubePixels, probe.pixel[0], probe.pixel[1]),
    }));
    const shadowed = cubeSamples[0]!.rgba;
    assert(shadowed[0]! <= 32, 'cube-only off-camera GLB caster should shadow the receiver point; got ' + shadowed);
    const litControls = cubeSamples.filter(sample => sample.name !== 'shadow-center' && sample.rgba[0]! >= 223);
    assert(litControls.length > 0,
      'cube-only caster should leave at least one separate receiver point lit; samples=' + JSON.stringify(cubeSamples));

    const groundPlan = controller.submitFrame(CAMERA, VIEWER_CSM_OFF_CAMERA_SAMPLE_LIGHT_RAY,
      groundOnlyCasterBatch, encodeReceiver, bounds.records);
    assert(groundPlan !== undefined && groundPlan.casterBoundsStatus === 'applied', 'ground-only caster diagnostic frame failed');
    const groundCasterPixels = await readPixels(device, output);
    const groundCasterSamples = probePixels.map(probe => ({
      name: probe.name,
      rgba: pixelAt(groundCasterPixels, probe.pixel[0], probe.pixel[1]),
    }));
    assert(groundCasterSamples.every(sample => sample.rgba[0]! >= 223),
      'ground-only OPAQUE caster must not self-shadow these receiver probes at production bias; got ' + JSON.stringify(groundCasterSamples));

    const groundOnlyBatch = { positions: emptyCasterBuffer!, vertexCount: 0, casterCount: 0 };
    const groundOnlyPlan = controller.submitFrame(CAMERA, VIEWER_CSM_OFF_CAMERA_SAMPLE_LIGHT_RAY,
      groundOnlyBatch, encodeReceiver, bounds.records);
    assert(groundOnlyPlan !== undefined && groundOnlyPlan.casterBoundsStatus === 'applied', 'empty-map control frame failed');
    const emptyMapPixels = await readPixels(device, output);
    const emptyMapSamples = probePixels.map(probe => ({
      name: probe.name,
      rgba: pixelAt(emptyMapPixels, probe.pixel[0], probe.pixel[1]),
    }));
    assert(emptyMapSamples.every(sample => sample.rgba[0]! >= 223),
      'empty-map ground control should be lit at every sampled receiver point; got ' + JSON.stringify(emptyMapSamples));
    assert(uncaptured.length === 0, 'uncaptured WebGPU error: ' + (uncaptured[0]?.message ?? ''));

    result.textContent = JSON.stringify({
      status: 'PASS',
      url: location.href,
      casterCount: plan.casterCount,
      cubeOnlyCasterVertices: cubeOnlyPositions.length / 3,
      boundsStatus: plan.casterBoundsStatus,
      depthBiasSettings: { rasterDepthBias: 2, slopeScale: 1.5, receiverBias: 0.001 },
      samplePreset: CAMERA,
      shadowWorldPoint: VIEWER_CSM_OFF_CAMERA_SAMPLE_PRESET.expectedShadowPoint,
      probeSamplesWithAllGlbCasters: allCasterSamples,
      probeSamplesWithCubeOnlyCaster: cubeSamples,
      probeSamplesWithGroundOnlyCaster: groundCasterSamples,
      probeSamplesWithEmptyShadowMaps: emptyMapSamples,
      groundOnlyCasterShowsAnySelfShadow: groundCasterSamples.some(sample => sample.rgba[0]! < 223),
      receiverGeometry: { source: 'generated GLB OPAQUE ground plane', indices: receiverPrimitive.indices.length },
      casterGeometry: { source: 'generated GLB OPAQUE cube outside camera frustum', vertices: prepared.vertexCount },
      limitations: [
        'Standalone WebGPU fixture, not the viewer render pipeline.',
        'Checks only this deterministic camera/light/sample arrangement and six readback points.',
        'Raster/receiver bias balances acne and Peter-panning; these values are verified only for this sample and are not a general quality guarantee.',
        'MASK/BLEND, animated, skinned, or morphed caster paths are not exercised.',
        'The sample is authored for a ray direction of [-1,-1,-1]/sqrt(3); other directions require another geometric test.',
      ],
    }, null, 2);
  } finally {
    output?.destroy();
    sceneUniform?.destroy();
    receiverIndexBuffer?.destroy();
    receiverPositionBuffer?.destroy();
    casterBuffer?.destroy();
    cubeOnlyBuffer?.destroy();
    groundOnlyBuffer?.destroy();
    emptyCasterBuffer?.destroy();
    controller?.dispose();
    device.destroy();
  }
}

run().catch(error => {
  const output = document.querySelector<HTMLPreElement>('#result');
  if (output) output.textContent = 'FAIL: ' + (error instanceof Error ? error.stack : String(error));
});
