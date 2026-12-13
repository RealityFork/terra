import { PerInstancePositionLodSelector } from '../src/terra/geometry/instance-position-lod.ts';
import { AttributeAwareLodGpuGeometryCache } from '../src/terra/geometry/attribute-aware-lod-gpu-cache.ts';
import type { AttributeAwareLodVertexFormat } from '../src/terra/geometry/attribute-aware-lod-gpu-cache.ts';
import type { PreparedAttributeAwareLodLevel } from '../src/terra/geometry/attribute-aware-lod-preparation.ts';
import { verifyAttributeAwareInstanceLodScenario } from './terra-attribute-aware-instance-lod-gpu.browser.ts';

const SHADER = `
struct Instance { view: vec4f, depth: vec4f }
@group(0) @binding(0) var<uniform> instance: Instance;
@group(0) @binding(1) var checkerTexture: texture_2d<f32>;
@group(0) @binding(2) var checkerSampler: sampler;
struct VertexOut {
  @builtin(position) clipPosition: vec4f,
  @location(0) normal: vec3f,
  @location(1) uv: vec2f,
  @location(2) color: vec4f,
}
@vertex
fn vs(
  @location(0) position: vec3f,
  @location(1) normal: vec3f,
  @location(2) uv: vec2f,
  @location(3) color: vec4f,
) -> VertexOut {
  let distance = instance.view.x;
  let modelX = instance.view.y;
  let aspect = instance.view.z;
  let focal = instance.view.w;
  let farPlane = instance.depth.x;
  let nearPlane = instance.depth.y;
  let viewDepth = max(distance - position.z, nearPlane * 0.01);
  let clipDepth = farPlane / (farPlane - nearPlane) * viewDepth -
                  farPlane * nearPlane / (farPlane - nearPlane);
  var output: VertexOut;
  output.clipPosition = vec4f((position.x + modelX) * focal / aspect, position.y * focal, clipDepth, viewDepth);
  output.normal = normalize(normal);
  output.uv = uv * 7.0;
  output.color = color;
  return output;
}
@fragment
fn fs(input: VertexOut) -> @location(0) vec4f {
  let checker = textureSample(checkerTexture, checkerSampler, input.uv);
  let diffuse = max(dot(normalize(input.normal), normalize(vec3f(-0.35, 0.45, 1.0))), 0.0);
  return vec4f(checker.rgb * input.color.rgb * (0.28 + 0.72 * diffuse), input.color.a);
}
`;

export interface AttributeAwareLodGpuCacheFixtureController {
  updateDistances(nearDistance: number, farDistance: number): void;
  dispose(): void;
}

function formatComponents(format: AttributeAwareLodVertexFormat): number {
  return format === 'float32x2' ? 2 : format === 'float32x3' ? 3 : 4;
}
function valuesFor(level: PreparedAttributeAwareLodLevel, semantic: string): Float32Array {
  if (semantic === 'POSITION') return level.positions;
  const values = level.attributes[semantic as keyof typeof level.attributes];
  if (!values) throw new Error('CPU prepared level has no ' + semantic);
  return values;
}
function expectedVertexBytes(level: PreparedAttributeAwareLodLevel, layout: readonly {
  semantic: string; offset: number; format: AttributeAwareLodVertexFormat;
}[], stride: number): Uint8Array {
  if (stride % 4 !== 0) throw new Error('cache returned a non-float-aligned vertex stride');
  const floatsPerVertex = stride / 4;
  const vertexCount = level.positions.length / 3;
  const expected = new Float32Array(vertexCount * floatsPerVertex);
  for (const attribute of layout) {
    const components = formatComponents(attribute.format);
    const source = valuesFor(level, attribute.semantic);
    if (source.length !== vertexCount * components) {
      throw new Error('CPU attribute length does not match cache layout for ' + attribute.semantic);
    }
    const componentOffset = attribute.offset / 4;
    for (let vertex = 0; vertex < vertexCount; vertex += 1) {
      expected.set(
        source.subarray(vertex * components, (vertex + 1) * components),
        vertex * floatsPerVertex + componentOffset,
      );
    }
  }
  return new Uint8Array(expected.buffer);
}
function expectedIndexBytes(level: PreparedAttributeAwareLodLevel): Uint8Array {
  return new Uint8Array(new Uint32Array(level.indices).buffer);
}
function equalBytes(a: Uint8Array, b: Uint8Array): boolean {
  if (a.byteLength !== b.byteLength) return false;
  for (let i = 0; i < a.length; i += 1) if (a[i] !== b[i]) return false;
  return true;
}
async function readGpuBuffer(
  device: GPUDevice,
  source: GPUBuffer,
  size: number,
  label: string,
): Promise<Uint8Array> {
  const staging = device.createBuffer({
    label,
    size,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  try {
    const encoder = device.createCommandEncoder({ label: label + ' copy encoder' });
    encoder.copyBufferToBuffer(source, 0, staging, 0, size);
    device.queue.submit([encoder.finish()]);
    await staging.mapAsync(GPUMapMode.READ);
    return new Uint8Array(staging.getMappedRange().slice(0));
  } finally {
    try { staging.unmap(); } catch { /* It may not have been mapped after a validation failure. */ }
    staging.destroy();
  }
}
function modelView(distance: number, xOffset: number): Float32Array {
  const matrix = new Float32Array(16);
  matrix[0] = matrix[5] = matrix[10] = matrix[15] = 1;
  matrix[12] = xOffset;
  matrix[14] = -distance;
  return matrix;
}
function selectAt(
  selector: PerInstancePositionLodSelector,
  prepared: ReturnType<typeof verifyAttributeAwareInstanceLodScenario>['prepared'],
  radius: number,
  distance: number,
  centerNdc: number,
  pixelTolerance: number,
  canvas: HTMLCanvasElement,
) {
  const aspect = canvas.width / Math.max(1, canvas.height);
  const focal = 1 / Math.tan(Math.PI / 6);
  const modelX = centerNdc * distance * aspect / focal;
  return selector.select(
    prepared,
    { center: [0, 0, 0], radius },
    modelView(distance, modelX),
    { verticalFovRadians: Math.PI / 3, viewportHeightPixels: canvas.height, nearPlane: 0.1 },
    { pixelTolerance },
  );
}
function layoutDescriptor(level: ReturnType<AttributeAwareLodGpuCache['acquire']> extends Promise<infer T> ? T : never) {
  const source = level.getLevel(0);
  return {
    arrayStride: source.vertexStride,
    attributes: source.vertexAttributes.map((attribute) => ({
      shaderLocation: attribute.semantic === 'POSITION' ? 0
        : attribute.semantic === 'NORMAL' ? 1
        : attribute.semantic === 'TEXCOORD_0' ? 2
        : attribute.semantic === 'COLOR_0' ? 3 : 4,
      offset: attribute.offset,
      format: attribute.format,
    })),
  };
}
function createChecker(device: GPUDevice): GPUTexture {
  const size = 16;
  const bytes = new Uint8Array(size * size * 4);
  for (let y = 0; y < size; y += 1) for (let x = 0; x < size; x += 1) {
    const bright = ((x >> 1) + (y >> 1)) % 2 === 0;
    const offset = (y * size + x) * 4;
    bytes[offset] = bright ? 238 : 38;
    bytes[offset + 1] = bright ? 220 : 72;
    bytes[offset + 2] = bright ? 160 : 126;
    bytes[offset + 3] = 255;
  }
  const texture = device.createTexture({
    label: 'GPU cache QA checker texture',
    size: [size, size, 1],
    format: 'rgba8unorm',
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
  });
  try {
    device.queue.writeTexture({ texture }, bytes, { bytesPerRow: size * 4 }, [size, size, 1]);
  } catch (error) {
    texture.destroy();
    throw error;
  }
  return texture;
}

export async function createAttributeAwareLodGpuCacheFixture(
  device: GPUDevice,
  context: GPUCanvasContext,
  canvas: HTMLCanvasElement,
  status: HTMLElement,
  nearControl: HTMLInputElement,
  farControl: HTMLInputElement,
): Promise<AttributeAwareLodGpuCacheFixtureController> {
  const scenario = verifyAttributeAwareInstanceLodScenario(canvas.height);
  const { source, prepared, radius, pixelTolerance } = scenario;
  const cache = new AttributeAwareLodGpuGeometryCache(device, { readbackForTests: true });
  let first: Awaited<ReturnType<typeof cache.acquire>> | undefined;
  let shared: Awaited<ReturnType<typeof cache.acquire>> | undefined;
  let active: Awaited<ReturnType<typeof cache.acquire>> | undefined;
  let texture: GPUTexture | undefined;
  let depth: GPUTexture | undefined;
  let nearUniform: GPUBuffer | undefined;
  let farUniform: GPUBuffer | undefined;
  let disposed = false;

  const setFailure = (message: string): void => {
    status.dataset.state = 'fail';
    status.textContent = 'FAIL: ' + message;
  };
  try {
    first = await cache.acquire(source);
    shared = await cache.acquire(source);
    if (first.levelCount !== source.levels.length || shared.levelCount !== source.levels.length) {
      throw new Error('shared acquire returned a mismatched level count');
    }
    if (first.byteSize !== shared.byteSize) throw new Error('shared acquire changed resident byte count');
    for (let index = 0; index < first.levelCount; index += 1) {
      const a = first.getLevel(index), b = shared.getLevel(index), cpu = source.levels[index]!;
      if (a.vertexBuffer !== b.vertexBuffer || a.indexBuffer !== b.indexBuffer) {
        throw new Error('same prepared identity did not reuse both buffers at LOD ' + index);
      }
      if (a.triangleCount !== cpu.triangleCount || a.indexCount !== cpu.indices.length ||
          a.errorBound !== cpu.objectSpaceErrorBound) {
        throw new Error('GPU level metadata disagrees with the source prepared LOD ' + index);
      }
      const vertexBytes = await readGpuBuffer(device, a.vertexBuffer, a.vertexStride * cpu.positions.length / 3, 'LOD ' + index + ' vertex readback');
      const indexBytes = await readGpuBuffer(device, a.indexBuffer, cpu.indices.byteLength, 'LOD ' + index + ' index readback');
      if (!equalBytes(vertexBytes, expectedVertexBytes(cpu, a.vertexAttributes, a.vertexStride))) {
        throw new Error('GPU vertex bytes do not match prepared POSITION/attributes for LOD ' + index);
      }
      if (!equalBytes(indexBytes, expectedIndexBytes(cpu))) {
        throw new Error('GPU index bytes do not match prepared indices for LOD ' + index);
      }
    }

    first.release();
    first = undefined;
    if (shared.getLevel(0).indexCount !== source.levels[0]!.indices.length) {
      throw new Error('releasing one shared handle invalidated its sibling');
    }
    const oldSourceBuffers = [shared.getLevel(0).vertexBuffer, shared.getLevel(0).indexBuffer];
    shared.release();
    shared = undefined;

    active = await cache.acquire(source);
    if (active.getLevel(0).vertexBuffer === oldSourceBuffers[0] ||
        active.getLevel(0).indexBuffer === oldSourceBuffers[1]) {
      throw new Error('release of last handle followed by reacquire did not upload a fresh buffer generation');
    }
    const freshIndexBytes = await readGpuBuffer(device, active.getLevel(0).indexBuffer, source.levels[0]!.indices.byteLength, 'Reacquired source index readback');
    if (!equalBytes(freshIndexBytes, expectedIndexBytes(source.levels[0]!))) {
      throw new Error('reacquired source index data differs from prepared source');
    }

    const module = device.createShaderModule({ label: 'Attribute-aware GPU cache QA WGSL', code: SHADER });
    const format = navigator.gpu.getPreferredCanvasFormat();
    context.configure({ device, format, alphaMode: 'opaque' });
    const pipeline = device.createRenderPipeline({
      label: 'Attribute-aware GPU cache selected-level draw',
      layout: 'auto',
      vertex: {
        module,
        entryPoint: 'vs',
        buffers: [layoutDescriptor(active)],
      },
      fragment: { module, entryPoint: 'fs', targets: [{ format }] },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      depthStencil: { format: 'depth24plus', depthWriteEnabled: true, depthCompare: 'less' },
    });
    texture = createChecker(device);
    const sampler = device.createSampler({ addressModeU: 'repeat', addressModeV: 'repeat', magFilter: 'nearest', minFilter: 'nearest' });
    nearUniform = device.createBuffer({
      label: 'GPU cache QA near instance uniforms',
      size: 32,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    farUniform = device.createBuffer({
      label: 'GPU cache QA far instance uniforms',
      size: 32,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    const makeBindGroup = (uniform: GPUBuffer): GPUBindGroup => device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: uniform } },
        { binding: 1, resource: texture!.createView() },
        { binding: 2, resource: sampler },
      ],
    });
    const nearGroup = makeBindGroup(nearUniform);
    const farGroup = makeBindGroup(farUniform);
    depth = device.createTexture({
      label: 'GPU cache QA depth buffer',
      size: [canvas.width, canvas.height, 1],
      format: 'depth24plus',
      usage: GPUTextureUsage.RENDER_ATTACHMENT,
    });
    const nearSelector = new PerInstancePositionLodSelector();
    const farSelector = new PerInstancePositionLodSelector();

    const updateDistances = (nearDistance: number, farDistance: number): void => {
      if (disposed || !active) return;
      if (![nearDistance, farDistance].every((value) => Number.isFinite(value) && value > 0)) {
        throw new Error('camera distances must be finite positive numbers');
      }
      const aspect = canvas.width / Math.max(1, canvas.height);
      const focal = 1 / Math.tan(Math.PI / 6);
      const camera = { verticalFovRadians: Math.PI / 3, viewportHeightPixels: canvas.height, nearPlane: 0.1 };
      const near = selectAt(nearSelector, prepared, radius, nearDistance, -0.43, pixelTolerance, canvas);
      const far = selectAt(farSelector, prepared, radius, farDistance, 0.43, pixelTolerance, canvas);
      const writeInstance = (uniform: GPUBuffer, distance: number, centerNdc: number): void => {
        const modelX = centerNdc * distance * aspect / focal;
        device.queue.writeBuffer(uniform, 0, new Float32Array([distance, modelX, aspect, focal, 1000, 0.1, 0, 0]));
      };
      writeInstance(nearUniform!, nearDistance, -0.43);
      writeInstance(farUniform!, farDistance, 0.43);
      const nearGpu = active!.getLevel(near.selection.levelIndex);
      const farGpu = active!.getLevel(far.selection.levelIndex);
      if (nearGpu.triangleCount !== near.level.triangleCount || farGpu.triangleCount !== far.level.triangleCount) {
        throw new Error('selected GPU buffer metadata does not match CPU LOD selection');
      }
      const encoder = device.createCommandEncoder({ label: 'GPU cache QA draw encoder' });
      const pass = encoder.beginRenderPass({
        colorAttachments: [{
          view: context.getCurrentTexture().createView(),
          clearValue: { r: 0.055, g: 0.075, b: 0.1, a: 1 },
          loadOp: 'clear',
          storeOp: 'store',
        }],
        depthStencilAttachment: {
          view: depth!.createView(),
          depthClearValue: 1,
          depthLoadOp: 'clear',
          depthStoreOp: 'store',
        },
      });
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, nearGroup);
      pass.setVertexBuffer(0, nearGpu.vertexBuffer);
      pass.setIndexBuffer(nearGpu.indexBuffer, 'uint32');
      pass.drawIndexed(nearGpu.indexCount);
      pass.setBindGroup(0, farGroup);
      pass.setVertexBuffer(0, farGpu.vertexBuffer);
      pass.setIndexBuffer(farGpu.indexBuffer, 'uint32');
      pass.drawIndexed(farGpu.indexCount);
      pass.end();
      device.queue.submit([encoder.finish()]);
      const formatSelected = (label: string, selected: ReturnType<typeof selectAt>): string => {
        const gpuLevel = active!.getLevel(selected.selection.levelIndex);
        return label + ': level ' + selected.selection.levelIndex + ', ' + gpuLevel.triangleCount +
          ' triangles, object error ' + gpuLevel.errorBound.toPrecision(5) +
          ', screen bound ' + selected.selection.screenSpaceErrorBound.toPrecision(4) + ' px' +
          (selected.selection.nearPlaneUnbounded ? ' (source forced at near plane)' : '');
      };
      status.dataset.state = 'pass';
      status.textContent = [
        'PASS: exact cache upload readback, shared acquire, release/reacquire, and indexed draw',
        'Exact vertex/index GPU readback matched all ' + active!.levelCount + ' CPU prepared levels.',
        'Same prepared-set identity shared buffers across both acquires.',
        formatSelected('Near instance', near),
        formatSelected('Far instance', far),
        'Prepared triangles: ' + active!.levelCount + ' levels, source ' + source.sourceTriangleCount + '.',
        'Default pixel tolerance: ' + pixelTolerance.toPrecision(4),
        'All levels were uploaded before selection; slider updates draw existing cache buffers.',
      ].join('\\n');
    };

    if (!(scenario.nearSelection.selection.levelIndex < scenario.farSelection.selection.levelIndex) ||
        scenario.nearPlaneSelection.selection.levelIndex !== 0 ||
        !scenario.nearPlaneSelection.selection.nearPlaneUnbounded) {
      throw new Error('preflight did not verify per-instance far-coarsening and near-plane source fallback');
    }
    updateDistances(Number(nearControl.value), Number(farControl.value));
    return {
      updateDistances,
      dispose(): void {
        if (disposed) return;
        disposed = true;
        active?.release();
        active = undefined;
        shared?.release();
        shared = undefined;
        first?.release();
        first = undefined;
        cache.dispose();
        texture?.destroy();
        depth?.destroy();
        nearUniform?.destroy();
        farUniform?.destroy();
      },
    };
  } catch (error) {
    first?.release();
    shared?.release();
    active?.release();
    cache.dispose();
    texture?.destroy();
    depth?.destroy();
    nearUniform?.destroy();
    farUniform?.destroy();
    throw error;
  }
}
