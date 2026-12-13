import { mat4, vec3 } from '../src/math.ts';
import { createDirectionalShadowMap, directionalShadowPcfWgsl } from '../src/terra/lighting/shadows/directional-shadow.ts';

const canvas = document.querySelector<HTMLCanvasElement>('#view')!;
const status = document.querySelector<HTMLElement>('#status')!;
const azimuth = document.querySelector<HTMLInputElement>('#azimuth')!;
const elevation = document.querySelector<HTMLInputElement>('#elevation')!;
const bias = document.querySelector<HTMLInputElement>('#bias')!;
const azimuthValue = document.querySelector<HTMLOutputElement>('#azimuth-value')!;
const elevationValue = document.querySelector<HTMLOutputElement>('#elevation-value')!;
const biasValue = document.querySelector<HTMLOutputElement>('#bias-value')!;

interface Geometry {
  readonly positions: Float32Array;
  readonly attributes: Float32Array;
}
function pushTriangle(
  positions: number[], attributes: number[],
  a: readonly number[], b: readonly number[], c: readonly number[],
  color: readonly number[], normal: readonly number[],
): void {
  for (const p of [a, b, c]) {
    positions.push(p[0], p[1], p[2]);
    attributes.push(color[0], color[1], color[2], normal[0], normal[1], normal[2]);
  }
}
function pushQuad(
  positions: number[], attributes: number[],
  a: readonly number[], b: readonly number[], c: readonly number[], d: readonly number[],
  color: readonly number[], normal: readonly number[],
): void {
  pushTriangle(positions, attributes, a, b, c, color, normal);
  pushTriangle(positions, attributes, a, c, d, color, normal);
}
function sceneGeometry(blockX: number): Geometry {
  const positions: number[] = [];
  const attributes: number[] = [];
  pushQuad(positions, attributes,
    [-4, 0, -4], [-4, 0, 4], [4, 0, 4], [4, 0, -4],
    [0.58, 0.67, 0.78], [0, 1, 0]);

  const x0 = blockX - 0.65, x1 = blockX + 0.65;
  const y0 = 0.02, y1 = 1.45, z0 = -0.65, z1 = 0.65;
  const orange = [0.92, 0.28, 0.09];
  pushQuad(positions, attributes, [x0,y1,z0], [x1,y1,z0], [x1,y1,z1], [x0,y1,z1], orange, [0,1,0]);
  pushQuad(positions, attributes, [x0,y0,z1], [x1,y0,z1], [x1,y0,z0], [x0,y0,z0], orange, [0,-1,0]);
  pushQuad(positions, attributes, [x1,y0,z0], [x1,y0,z1], [x1,y1,z1], [x1,y1,z0], orange, [1,0,0]);
  pushQuad(positions, attributes, [x0,y0,z1], [x0,y0,z0], [x0,y1,z0], [x0,y1,z1], orange, [-1,0,0]);
  pushQuad(positions, attributes, [x0,y0,z1], [x1,y0,z1], [x1,y1,z1], [x0,y1,z1], orange, [0,0,1]);
  pushQuad(positions, attributes, [x1,y0,z0], [x0,y0,z0], [x0,y1,z0], [x1,y1,z0], orange, [0,0,-1]);
  return { positions: new Float32Array(positions), attributes: new Float32Array(attributes) };
}

const shader = /* wgsl */ `
struct Uniforms {
  cameraVP: mat4x4<f32>,
  lightVP: mat4x4<f32>,
  params: vec4<f32>,
};
@group(0) @binding(0) var<uniform> uniforms: Uniforms;
struct VertexOut {
  @builtin(position) position: vec4<f32>,
  @location(0) world: vec3<f32>,
  @location(1) color: vec3<f32>,
  @location(2) normal: vec3<f32>,
  @location(3) lightClip: vec4<f32>,
};
@vertex fn vs(
  @location(0) worldPosition: vec3<f32>,
  @location(1) color: vec3<f32>,
  @location(2) normal: vec3<f32>,
) -> VertexOut {
  var out: VertexOut;
  out.position = uniforms.cameraVP * vec4<f32>(worldPosition, 1.0);
  out.world = worldPosition;
  out.color = color;
  out.normal = normal;
  out.lightClip = uniforms.lightVP * vec4<f32>(worldPosition, 1.0);
  return out;
}
${directionalShadowPcfWgsl.replaceAll('@group(0)', '@group(1)')}
@fragment fn fs(input: VertexOut) -> @location(0) vec4<f32> {
  let lightDirection = normalize(uniforms.params.yzw);
  let diffuse = max(dot(normalize(input.normal), lightDirection), 0.0);
  let visibility = terraDirectionalShadow(input.lightClip, uniforms.params.x);
  let linearColor = input.color * (vec3<f32>(0.16) + vec3<f32>(0.95 * diffuse * visibility));
  let mapped = linearColor / (linearColor + vec3<f32>(1.0));
  return vec4<f32>(pow(max(mapped, vec3<f32>(0.0)), vec3<f32>(1.0 / 2.2)), 1.0);
}
`;

async function start(): Promise<void> {
  if (!navigator.gpu) throw new Error('This browser does not expose WebGPU.');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('No WebGPU adapter is available.');
  const device = await adapter.requestDevice();
  const context = canvas.getContext('webgpu');
  if (!context) throw new Error('Could not create a WebGPU canvas context.');
  const format = navigator.gpu.getPreferredCanvasFormat();
  context.configure({ device, format, alphaMode: 'opaque' });

  const shadow = await createDirectionalShadowMap(device, {
    width: Math.min(1024, device.limits.maxTextureDimension2D),
    height: Math.min(1024, device.limits.maxTextureDimension2D),
    depthBias: 1,
    depthBiasSlopeScale: 1,
  });
  const vertexCapacity = 42;
  const positionBuffer = device.createBuffer({
    size: vertexCapacity * 12, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
  });
  const attributeBuffer = device.createBuffer({
    size: vertexCapacity * 24, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
  });
  const uniformBuffer = device.createBuffer({
    size: 144, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });
  const module = device.createShaderModule({ code: shader });
  const pipeline = device.createRenderPipeline({
    layout: 'auto',
    vertex: {
      module, entryPoint: 'vs',
      buffers: [
        { arrayStride: 12, attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x3' }] },
        { arrayStride: 24, attributes: [
          { shaderLocation: 1, offset: 0, format: 'float32x3' },
          { shaderLocation: 2, offset: 12, format: 'float32x3' },
        ] },
      ],
    },
    fragment: { module, entryPoint: 'fs', targets: [{ format }] },
    primitive: { topology: 'triangle-list', cullMode: 'none' },
    depthStencil: { format: 'depth24plus', depthWriteEnabled: true, depthCompare: 'less' },
  });
  const uniformGroup = device.createBindGroup({
    layout: pipeline.getBindGroupLayout(0),
    entries: [{ binding: 0, resource: { buffer: uniformBuffer, size: 144 } }],
  });
  const shadowGroup = device.createBindGroup({
    layout: pipeline.getBindGroupLayout(1),
    entries: [
      { binding: 0, resource: shadow.depthView },
      { binding: 1, resource: shadow.comparisonSampler },
    ],
  });
  let depth: GPUTexture | undefined;
  let animation = 0;
  let stopped = false;
  const camera = vec3.fromValues(7, 5, 8);
  const target = vec3.fromValues(0, 0.5, 0);
  const view = mat4.create(), projection = mat4.create(), cameraVP = mat4.create();
  const lightView = mat4.create(), lightProjection = new Float32Array(16), lightVP = mat4.create();
  const uniforms = new Float32Array(36);

  function render(time: number): void {
    if (stopped) return;
    const pixelRatio = Math.min(window.devicePixelRatio || 1, 2);
    const width = Math.max(1, Math.floor(canvas.clientWidth * pixelRatio));
    const height = Math.max(1, Math.floor(canvas.clientHeight * pixelRatio));
    if (!depth || canvas.width !== width || canvas.height !== height) {
      canvas.width = width;
      canvas.height = height;
      context.configure({ device, format, alphaMode: 'opaque' });
      depth?.destroy();
      depth = device.createTexture({
        size: [width, height], format: 'depth24plus', usage: GPUTextureUsage.RENDER_ATTACHMENT,
      });
    }
    const blockX = Math.sin(time * 0.0007) * 1.7;
    const geometry = sceneGeometry(blockX);
    device.queue.writeBuffer(positionBuffer, 0, new Float32Array(geometry.positions));
    device.queue.writeBuffer(attributeBuffer, 0, new Float32Array(geometry.attributes));

    const az = Number(azimuth.value) * Math.PI / 180;
    const el = Number(elevation.value) * Math.PI / 180;
    const lightDirection = vec3.fromValues(Math.sin(az) * Math.cos(el), Math.sin(el), Math.cos(az) * Math.cos(el));
    const lightEye = vec3.fromValues(lightDirection[0] * 12, 0.5 + lightDirection[1] * 12, lightDirection[2] * 12);
    mat4.lookAt(view, camera, target, [0, 1, 0]);
    mat4.perspectiveZO(projection, Math.PI / 3, width / height, 0.1, 50);
    mat4.multiply(cameraVP, projection, view);
    mat4.lookAt(lightView, lightEye, target, [0, 1, 0]);
    lightProjection.fill(0);
    lightProjection[0] = 0.2; lightProjection[5] = 0.2;
    lightProjection[10] = 1 / (0.1 - 30);
    lightProjection[14] = 0.1 / (0.1 - 30);
    lightProjection[15] = 1;
    mat4.multiply(lightVP, lightProjection, lightView);

    uniforms.set(cameraVP, 0);
    uniforms.set(lightVP, 16);
    uniforms.set([Number(bias.value), ...lightDirection], 32);
    device.queue.writeBuffer(uniformBuffer, 0, uniforms);
    const encoder = device.createCommandEncoder();
    shadow.encodeCasters(encoder, positionBuffer, geometry.positions.length / 3, lightVP);
    const pass = encoder.beginRenderPass({
      colorAttachments: [{
        view: context.getCurrentTexture().createView(), loadOp: 'clear', storeOp: 'store',
        clearValue: { r: 0.025, g: 0.04, b: 0.065, a: 1 },
      }],
      depthStencilAttachment: {
        view: depth!.createView(), depthLoadOp: 'clear', depthClearValue: 1, depthStoreOp: 'store',
      },
    });
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, uniformGroup);
    pass.setBindGroup(1, shadowGroup);
    pass.setVertexBuffer(0, positionBuffer);
    pass.setVertexBuffer(1, attributeBuffer);
    pass.draw(geometry.positions.length / 3);
    pass.end();
    device.queue.submit([encoder.finish()]);

    azimuthValue.value = `${azimuth.value}°`;
    elevationValue.value = `${elevation.value}°`;
    biasValue.value = Number(bias.value).toFixed(4);
    status.textContent = `Blocker moving · light elevation ${elevation.value}° · PCF 3×3`;
    animation = requestAnimationFrame(render);
  }

  device.lost.then((info) => {
    stopped = true;
    cancelAnimationFrame(animation);
    status.textContent = `WebGPU device lost: ${info.message || info.reason}`;
  });
  window.addEventListener('beforeunload', () => {
    stopped = true;
    cancelAnimationFrame(animation);
    shadow.destroy();
    positionBuffer.destroy();
    attributeBuffer.destroy();
    uniformBuffer.destroy();
    depth?.destroy();
    device.destroy();
  }, { once: true });
  animation = requestAnimationFrame(render);
}
start().catch((error: unknown) => {
  status.textContent = `Failed: ${error instanceof Error ? error.message : String(error)}`;
  console.error(error);
});
