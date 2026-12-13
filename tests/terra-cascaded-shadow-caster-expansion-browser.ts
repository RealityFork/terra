import {
  fitPerspectiveCascadeToDirectionalLight,
  type CascadedShadowFit,
  type CascadedShadowVec3,
  type PerspectiveShadowCamera,
} from '../src/terra/lighting/shadows/cascaded-shadow.ts';
import { expandCascadeForCasterAabbs, type CascadedShadowWorldAabb } from '../src/terra/lighting/shadows/cascaded-shadow-caster-expansion.ts';
import { createCascadedDirectionalShadowMaps, cascadedDirectionalShadowWgsl } from '../src/terra/lighting/shadows/cascaded-shadow-gpu.ts';

const result = document.querySelector<HTMLPreElement>('#result')!;
const MAP_SIZE = 64;
const camera: PerspectiveShadowCamera = {
  position: [0, 0, 0],
  forward: [0, 0, -1],
  up: [0, 1, 0],
  verticalFovRadians: Math.PI / 3,
  aspect: 1,
  nearDistance: 1,
  farDistance: 10,
};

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

function makeOffCameraCaster(fit: CascadedShadowFit, sampleWorld: CascadedShadowVec3): {
  readonly vertices: Float32Array;
  readonly bounds: CascadedShadowWorldAabb;
  readonly cameraVisibleVertices: number;
} {
  const centerX = fit.lightRight[0] * sampleWorld[0] + fit.lightRight[1] * sampleWorld[1] + fit.lightRight[2] * sampleWorld[2];
  const centerY = fit.lightUp[0] * sampleWorld[0] + fit.lightUp[1] * sampleWorld[1] + fit.lightUp[2] * sampleWorld[2];
  const nearCasterDepth = 0.5;
  // The broad rectangle is wholly outside the camera view, but its light-space
  // footprint crosses the sample receiver's ray and extends beyond the old fit.
  const left = Math.min(centerX - 20, fit.lightSpaceBounds.minX - fit.texelWorldSizeX * 4);
  const right = 0;
  const bottom = -4;
  const top = 4;
  const points = [
    lightPoint(fit, left, bottom, nearCasterDepth),
    lightPoint(fit, right, bottom, nearCasterDepth),
    lightPoint(fit, left, top, nearCasterDepth),
    lightPoint(fit, right, bottom, nearCasterDepth),
    lightPoint(fit, right, top, nearCasterDepth),
    lightPoint(fit, left, top, nearCasterDepth),
  ];
  const values = new Float32Array(points.flatMap(point => [...point]));
  const minimum: [number, number, number] = [Infinity, Infinity, Infinity];
  const maximum: [number, number, number] = [-Infinity, -Infinity, -Infinity];
  let cameraVisibleVertices = 0;
  const tanHalfFov = Math.tan(camera.verticalFovRadians * 0.5);
  for (const point of points) {
    for (let axis = 0; axis < 3; axis += 1) {
      minimum[axis] = Math.min(minimum[axis], point[axis]!);
      maximum[axis] = Math.max(maximum[axis], point[axis]!);
    }
    const viewDepth = -(point[2] - camera.position[2]);
    const halfExtent = viewDepth * tanHalfFov;
    if (viewDepth >= camera.nearDistance && viewDepth <= camera.farDistance &&
        Math.abs(point[0] - camera.position[0]) <= halfExtent &&
        Math.abs(point[1] - camera.position[1]) <= halfExtent) {
      cameraVisibleVertices += 1;
    }
  }
  return {
    vertices: values,
    bounds: { min: minimum, max: maximum },
    cameraVisibleVertices,
  };
}

async function readPixel(device: GPUDevice, texture: GPUTexture): Promise<Uint8Array> {
  const buffer = device.createBuffer({
    size: 256,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  try {
    const encoder = device.createCommandEncoder({ label: 'caster expansion pixel readback' });
    encoder.copyTextureToBuffer(
      { texture },
      { buffer, bytesPerRow: 256, rowsPerImage: 1 },
      [1, 1, 1],
    );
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
  device.addEventListener('uncapturederror', event => {
    uncaptured.push((event as GPUUncapturedErrorEvent).error);
  });

  let shadows: Awaited<ReturnType<typeof createCascadedDirectionalShadowMaps>> | undefined;
  let casterBuffer: GPUBuffer | undefined;
  let emptyBuffer: GPUBuffer | undefined;
  let receiverBuffer: GPUBuffer | undefined;
  let receiverMatrixBuffer: GPUBuffer | undefined;
  let output: GPUTexture | undefined;
  let receiverPipeline: GPURenderPipeline | undefined;
  let receiverGroup: GPUBindGroup | undefined;
  let receiverLayout: GPUBindGroupLayout | undefined;
  try {
    // Rays travel diagonally toward +X and -Z. A caster at camera-left/upstream
    // can therefore cast into the camera's visible center.
    const fit = fitPerspectiveCascadeToDirectionalLight(camera, [1, 0, -1], {
      width: MAP_SIZE,
      height: MAP_SIZE,
      nearDistance: 1,
      farDistance: 10,
    });
    const receiverWorld: CascadedShadowVec3 = [0, 0, -4];
    const caster = makeOffCameraCaster(fit, receiverWorld);
    assert(caster.cameraVisibleVertices === 0,
      'fixture geometry must stay outside the camera frustum');

    const expansion = expandCascadeForCasterAabbs(fit, [caster.bounds]);
    assert(expansion.includedCasterIndices.length === 1 && expansion.includedCasterIndices[0] === 0,
      'off-camera caster must pass projected-ray candidate selection');
    assert(expansion.expanded, 'off-camera caster bounds must expand the cascade');
    assert(expansion.fit.lightSpaceBounds.minX < fit.lightSpaceBounds.minX ||
      expansion.fit.lightSpaceBounds.maxX > fit.lightSpaceBounds.maxX,
    'expanded fit must extend light-space XY beyond the camera-only fit');

    casterBuffer = device.createBuffer({
      label: 'off-camera CSM caster vertices',
      size: caster.vertices.byteLength,
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    });
    emptyBuffer = device.createBuffer({
      label: 'empty CSM caster',
      size: 12,
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(
      casterBuffer,
      0,
      caster.vertices.buffer as ArrayBuffer,
      caster.vertices.byteOffset,
      caster.vertices.byteLength,
    );
    shadows = await createCascadedDirectionalShadowMaps(device, {
      width: MAP_SIZE,
      height: MAP_SIZE,
      cascadeCount: 1,
    });
    const receiverViewDepth = -receiverWorld[2];
    shadows.renderCastersAndSubmit(
      [{ positions: casterBuffer, vertexCount: caster.vertices.length / 3 }],
      [expansion.fit.lightViewProjection],
    );

    receiverLayout = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform', minBindingSize: 64 } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform', minBindingSize: 32 } },
      ],
    });
    receiverMatrixBuffer = device.createBuffer({
      label: 'off-camera caster expanded light matrix',
      size: 64,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    const matrixBytes = expansion.fit.lightViewProjection;
    device.queue.writeBuffer(
      receiverMatrixBuffer,
      0,
      matrixBytes.buffer as ArrayBuffer,
      matrixBytes.byteOffset,
      matrixBytes.byteLength,
    );
    receiverBuffer = device.createBuffer({
      label: 'off-camera caster receiver probe',
      size: 32,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(receiverBuffer, 0, new Float32Array([
      receiverWorld[0], receiverWorld[1], receiverWorld[2], 1,
      receiverViewDepth, camera.farDistance, 0.0001, 0,
    ]));
    const module = device.createShaderModule({
      label: 'off-camera caster receiver shader',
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
    assert(shaderErrors.length === 0,
      'receiver shader compilation failed: ' + shaderErrors.map(message => message.message).join(' | '));

    const pipelineLayout = device.createPipelineLayout({
      bindGroupLayouts: [shadows.receiverBindGroupLayout, receiverLayout],
    });
    device.pushErrorScope('validation');
    receiverPipeline = device.createRenderPipeline({
      label: 'off-camera caster receiver probe pipeline',
      layout: pipelineLayout,
      vertex: { module, entryPoint: 'vs' },
      fragment: { module, entryPoint: 'fs', targets: [{ format: 'rgba8unorm' }] },
      primitive: { topology: 'triangle-list' },
    });
    const pipelineError = await device.popErrorScope();
    assert(pipelineError === null,
      'receiver pipeline validation failed: ' + (pipelineError?.message ?? ''));

    receiverGroup = device.createBindGroup({
      layout: receiverLayout,
      entries: [
        { binding: 0, resource: { buffer: receiverMatrixBuffer!, size: 64 } },
        { binding: 1, resource: { buffer: receiverBuffer, size: 32 } },
      ],
    });
    output = device.createTexture({
      label: 'off-camera caster receiver readback target',
      size: [1, 1],
      format: 'rgba8unorm',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
    });

    const drawAndRead = async (): Promise<Uint8Array> => {
      const encoder = device.createCommandEncoder({ label: 'off-camera caster receiver pass' });
      const pass = encoder.beginRenderPass({
        colorAttachments: [{
          view: output!.createView(),
          loadOp: 'clear',
          storeOp: 'store',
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

    const shadowed = await drawAndRead();
    shadows.renderCastersAndSubmit([{ positions: emptyBuffer, vertexCount: 0 }], [expansion.fit.lightViewProjection]);
    const unshadowed = await drawAndRead();
    assert(shadowed[0] <= 8,
      'off-camera caster should occlude the visible receiver; got ' + Array.from(shadowed));
    assert(unshadowed[0] >= 247,
      'clearing caster geometry should restore visibility; got ' + Array.from(unshadowed));
    assert(uncaptured.length === 0,
      'uncaptured WebGPU error: ' + (uncaptured[0]?.message ?? ''));

    result.textContent = JSON.stringify({
      status: 'PASS',
      cameraVisibleCasterVertices: caster.cameraVisibleVertices,
      casterAabb: caster.bounds,
      originalLightBounds: fit.lightSpaceBounds,
      expandedLightBounds: expansion.fit.lightSpaceBounds,
      selectedCasterIndices: expansion.includedCasterIndices,
      receiverWorld,
      lightRayDirection: fit.lightDirection,
      shadowedReceiverRgba: Array.from(shadowed),
      emptyMapReceiverRgba: Array.from(unshadowed),
      limitations: [
        'Standalone synthetic fixture; not viewer integration.',
        'AABB candidate test is conservative and can include false positives.',
        'This tests shadow direction for rays traveling along lightDirection only.',
        'No claim about performance, filtering quality, animated casters, or per-pixel caster visibility.',
      ],
    }, null, 2);
  } finally {
    output?.destroy();
    receiverBuffer?.destroy();
    receiverMatrixBuffer?.destroy();
    casterBuffer?.destroy();
    emptyBuffer?.destroy();
    shadows?.destroy();
    device.destroy();
  }
}

run().catch(error => {
  result.textContent = 'FAIL: ' + (error instanceof Error ? error.stack : String(error));
});
