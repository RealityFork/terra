import {
  simplifyAttributeAwareMesh,
  type AttributeAwareMeshInput,
  type AttributeAwareMeshResult,
} from '../src/terra/geometry/mesh-simplify-attributes.ts';

const SHADER = `
struct Panel { offset: vec4f }
@group(0) @binding(0) var<uniform> panel: Panel;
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
  var output: VertexOut;
  output.clipPosition = vec4f((position.x + panel.offset.x) * 0.205, position.y * 0.205, position.z * 0.25, 1.0);
  output.normal = normalize(normal);
  output.uv = uv * 7.0;
  output.color = color;
  return output;
}
@fragment
fn fs(input: VertexOut) -> @location(0) vec4f {
  let texel = textureSample(checkerTexture, checkerSampler, input.uv);
  let light = 0.28 + 0.72 * max(dot(normalize(input.normal), normalize(vec3f(-0.35, 0.45, 1.0))), 0.0);
  return vec4f(texel.rgb * input.color.rgb * light, input.color.a);
}
`;

export interface AttributeAwareLodFixture {
  readonly input: AttributeAwareMeshInput;
  readonly sourceTriangleCount: number;
  readonly seamVertexPairs: readonly (readonly [number, number])[];
}

export interface AttributeAwareLodGpuController {
  updateTarget(targetTriangleCount: number): void;
  dispose(): void;
}

interface UploadedMesh {
  readonly vertex: GPUBuffer;
  readonly index: GPUBuffer;
  readonly triangleCount: number;
}

function normalize3(x: number, y: number, z: number): readonly [number, number, number] {
  const length = Math.hypot(x, y, z);
  return [x / length, y / length, z / length];
}

export function createAttributeAwareLodFixture(size = 12): AttributeAwareLodFixture {
  if (!Number.isSafeInteger(size) || size < 6 || size > 32) throw new Error('fixture size must be an integer in [6, 32]');
  const positions: number[] = [], normals: number[] = [], uvs: number[] = [], colors: number[] = [];
  const indices: number[] = [];
  const left: number[][] = [], right: number[][] = [];
  const middle = Math.floor((size - 1) / 2);
  const addVertex = (x: number, y: number, rightChart: boolean): number => {
    const id = positions.length / 3;
    const u = x / (size - 1), v = y / (size - 1);
    const px = x - (size - 1) / 2, py = y - (size - 1) / 2;
    const z = 0.18 * Math.sin(x * 0.64) * Math.cos(y * 0.51);
    const dzdx = 0.18 * 0.64 * Math.cos(x * 0.64) * Math.cos(y * 0.51);
    const dzdy = -0.18 * 0.51 * Math.sin(x * 0.64) * Math.sin(y * 0.51);
    const n = normalize3(-dzdx, -dzdy, 1);
    positions.push(px, py, z);
    normals.push(...n);
    uvs.push(u + (rightChart ? 0.45 : 0), v);
    colors.push(0.55 + 0.42 * u, 0.5 + 0.4 * v, rightChart ? 0.95 : 0.48, 1);
    return id;
  };
  for (let y = 0; y < size; y += 1) {
    left[y] = [];
    right[y] = [];
    for (let x = 0; x <= middle; x += 1) left[y]![x] = addVertex(x, y, false);
    for (let x = middle; x < size; x += 1) right[y]![x] = addVertex(x, y, true);
  }
  for (let y = 0; y < size - 1; y += 1) {
    for (let x = 0; x < middle; x += 1) {
      const a = left[y]![x]!, b = left[y]![x + 1]!, d = left[y + 1]![x]!, c = left[y + 1]![x + 1]!;
      indices.push(a, b, c, a, c, d);
    }
    for (let x = middle; x < size - 1; x += 1) {
      const a = right[y]![x]!, b = right[y]![x + 1]!, d = right[y + 1]![x]!, c = right[y + 1]![x + 1]!;
      indices.push(a, b, c, a, c, d);
    }
  }
  const seamVertexPairs = Array.from({ length: size }, (_, y) => [left[y]![middle]!, right[y]![middle]!] as const);
  return {
    input: {
      positions: new Float32Array(positions),
      indices: new Uint32Array(indices),
      attributes: {
        NORMAL: new Float32Array(normals),
        TEXCOORD_0: new Float32Array(uvs),
        COLOR_0: new Float32Array(colors),
      },
    },
    sourceTriangleCount: indices.length / 3,
    seamVertexPairs,
  };
}

function verifySeams(fixture: AttributeAwareLodFixture, result: AttributeAwareMeshResult): void {
  const uv = result.attributes.TEXCOORD_0;
  if (!uv) throw new Error('simplified result lost TEXCOORD_0');
  for (const [sourceLeft, sourceRight] of fixture.seamVertexPairs) {
    const left = result.sourceVertexToOutputVertex[sourceLeft]!;
    const right = result.sourceVertexToOutputVertex[sourceRight]!;
    if (left === 0xffff_ffff || right === 0xffff_ffff || left === right) {
      throw new Error('FAIL: a UV seam pair was removed or merged');
    }
    const lp = left * 3, rp = right * 3;
    if (result.positions[lp] !== result.positions[rp] ||
        result.positions[lp + 1] !== result.positions[rp + 1] ||
        result.positions[lp + 2] !== result.positions[rp + 2] ||
        Math.abs((uv[right * 2]! - uv[left * 2]!) - 0.45) > 1e-5) {
      throw new Error('FAIL: UV seam position or chart discontinuity changed');
    }
  }
}

function interleave(result: Pick<AttributeAwareMeshResult, 'positions' | 'attributes'>, panelOffset: number): Float32Array {
  const { positions, attributes } = result;
  const normals = attributes.NORMAL, uv = attributes.TEXCOORD_0, color = attributes.COLOR_0;
  if (!normals || !uv || !color) throw new Error('mesh is missing required shader attributes');
  const vertices = new Float32Array(positions.length / 3 * 12);
  for (let vertex = 0; vertex < positions.length / 3; vertex += 1) {
    const p = vertex * 3, t = vertex * 2, c = vertex * 4, out = vertex * 12;
    vertices[out] = positions[p]! + panelOffset;
    vertices[out + 1] = positions[p + 1]!;
    vertices[out + 2] = positions[p + 2]!;
    vertices[out + 3] = normals[p]!;
    vertices[out + 4] = normals[p + 1]!;
    vertices[out + 5] = normals[p + 2]!;
    vertices[out + 6] = uv[t]!;
    vertices[out + 7] = uv[t + 1]!;
    vertices[out + 8] = color[c]!;
    vertices[out + 9] = color[c + 1]!;
    vertices[out + 10] = color[c + 2]!;
    vertices[out + 11] = color[c + 3]!;
  }
  return vertices;
}

function uploadMesh(device: GPUDevice, result: AttributeAwareMeshResult, panelOffset: number, label: string): UploadedMesh {
  const vertexData = interleave(result, panelOffset);
  let vertex: GPUBuffer | undefined;
  let index: GPUBuffer | undefined;
  try {
    vertex = device.createBuffer({
      label: label + ' interleaved attributes',
      size: vertexData.byteLength,
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    });
    index = device.createBuffer({
      label: label + ' indices',
      size: result.indices.byteLength,
      usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(vertex, 0, new Float32Array(vertexData));
    device.queue.writeBuffer(index, 0, new Uint32Array(result.indices));
    return { vertex, index, triangleCount: result.indices.length / 3 };
  } catch (error) {
    vertex?.destroy();
    index?.destroy();
    throw error;
  }
}

function createCheckerTexture(device: GPUDevice): GPUTexture {
  const size = 16, bytes = new Uint8Array(size * size * 4);
  for (let y = 0; y < size; y += 1) for (let x = 0; x < size; x += 1) {
    const light = ((x >> 1) + (y >> 1)) % 2 === 0;
    const i = (y * size + x) * 4;
    bytes[i] = light ? 238 : 38;
    bytes[i + 1] = light ? 220 : 72;
    bytes[i + 2] = light ? 160 : 126;
    bytes[i + 3] = 255;
  }
  const texture = device.createTexture({
    label: 'Attribute-aware LOD checker texture',
    size: [size, size, 1],
    format: 'rgba8unorm',
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
  });
  device.queue.writeTexture({ texture }, bytes, { bytesPerRow: size * 4 }, [size, size, 1]);
  return texture;
}

export function createAttributeAwareLodGpuDemo(
  device: GPUDevice,
  context: GPUCanvasContext,
  canvas: HTMLCanvasElement,
  status: HTMLElement,
  targetControl: HTMLInputElement,
  fixture = createAttributeAwareLodFixture(),
): AttributeAwareLodGpuController {
  if (canvas.width < 1 || canvas.height < 1) throw new Error('canvas must have nonzero dimensions');
  const format = navigator.gpu.getPreferredCanvasFormat();
  context.configure({ device, format, alphaMode: 'opaque' });
  const shader = device.createShaderModule({ label: 'Attribute-aware LOD WGSL', code: SHADER });
  const pipeline = device.createRenderPipeline({
    label: 'Attribute-aware LOD comparison',
    layout: 'auto',
    vertex: {
      module: shader,
      entryPoint: 'vs',
      buffers: [{
        arrayStride: 48,
        attributes: [
          { shaderLocation: 0, offset: 0, format: 'float32x3' },
          { shaderLocation: 1, offset: 12, format: 'float32x3' },
          { shaderLocation: 2, offset: 24, format: 'float32x2' },
          { shaderLocation: 3, offset: 32, format: 'float32x4' },
        ],
      }],
    },
    fragment: { module: shader, entryPoint: 'fs', targets: [{ format }] },
    primitive: { topology: 'triangle-list', cullMode: 'none' },
  });

  const allocated: GPUBuffer[] = [];
  let checker: GPUTexture | undefined;
  let source: UploadedMesh | undefined;
  let simplified: UploadedMesh | undefined;
  let disposed = false;
  try {
    checker = createCheckerTexture(device);
    const sampler = device.createSampler({ addressModeU: 'repeat', addressModeV: 'repeat', magFilter: 'nearest', minFilter: 'nearest' });
    const sourceUniform = device.createBuffer({ label: 'source panel uniform', size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const lodUniform = device.createBuffer({ label: 'simplified panel uniform', size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    allocated.push(sourceUniform, lodUniform);
    const makeBindGroup = (uniform: GPUBuffer, xOffset: number): GPUBindGroup => {
      device.queue.writeBuffer(uniform, 0, new Float32Array([xOffset, 0, 0, 0]));
      return device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: uniform } },
          { binding: 1, resource: checker!.createView() },
          { binding: 2, resource: sampler },
        ],
      });
    };
    const sourceGroup = makeBindGroup(sourceUniform, -4.2);
    const lodGroup = makeBindGroup(lodUniform, 4.2);
    const sourceResult: AttributeAwareMeshResult = {
      positions: fixture.input.positions,
      indices: fixture.input.indices,
      attributes: fixture.input.attributes,
      sourceVertexToOutputVertex: new Uint32Array(0),
      inputTriangleCount: fixture.sourceTriangleCount,
      outputTriangleCount: fixture.sourceTriangleCount,
      targetTriangleCount: fixture.sourceTriangleCount,
      collapseCount: 0,
      targetReached: false,
      objectSpaceErrorBound: 0,
      attributesPreserved: true,
      protectedSeamVertexCount: fixture.seamVertexPairs.length * 2,
    };
    source = uploadMesh(device, sourceResult, -4.2, 'Source');
    allocated.push(source.vertex, source.index);

    const updateTarget = (targetTriangleCount: number): void => {
      if (disposed) return;
      if (!Number.isSafeInteger(targetTriangleCount) || targetTriangleCount < 1 || targetTriangleCount > fixture.sourceTriangleCount) {
        throw new Error('target triangle count is outside the source mesh range');
      }
      const result = simplifyAttributeAwareMesh(fixture.input, { targetTriangleCount });
      verifySeams(fixture, result);
      const next = uploadMesh(device, result, 4.2, 'Simplified target ' + targetTriangleCount);
      const old = simplified;
      simplified = next;
      allocated.push(next.vertex, next.index);
      old?.vertex.destroy();
      old?.index.destroy();
      const state = result.collapseCount > 0 && result.outputTriangleCount < result.inputTriangleCount ? 'pass' : 'fail';
      status.dataset.state = state;
      status.textContent = [
        state.toUpperCase() + ': source vs attribute-aware simplified indexed draw',
        'Source triangles: ' + result.inputTriangleCount,
        'Requested target: ' + result.targetTriangleCount,
        'Actual simplified triangles: ' + result.outputTriangleCount,
        'Protected seam vertices: ' + result.protectedSeamVertexCount + ' (expected pairs: ' + fixture.seamVertexPairs.length + ')',
        'Seam groups: ' + fixture.seamVertexPairs.length + '/' + fixture.seamVertexPairs.length + ' preserved',
        'Object-space geometry bound: ' + result.objectSpaceErrorBound.toPrecision(6),
        'Collapses: ' + result.collapseCount + (result.targetReached ? ' (target reached)' : ' (topology constraints stopped reduction early)'),
      ].join('\\n');
      targetControl.value = String(targetTriangleCount);
      render();
    };

    const render = (): void => {
      if (disposed || !source || !simplified) return;
      const encoder = device.createCommandEncoder({ label: 'Attribute-aware LOD compare frame' });
      const pass = encoder.beginRenderPass({
        colorAttachments: [{
          view: context.getCurrentTexture().createView(),
          clearValue: { r: 0.055, g: 0.075, b: 0.1, a: 1 },
          loadOp: 'clear',
          storeOp: 'store',
        }],
      });
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, sourceGroup);
      pass.setVertexBuffer(0, source.vertex);
      pass.setIndexBuffer(source.index, 'uint32');
      pass.drawIndexed(fixture.input.indices.length);
      pass.setBindGroup(0, lodGroup);
      pass.setVertexBuffer(0, simplified.vertex);
      pass.setIndexBuffer(simplified.index, 'uint32');
      pass.drawIndexed(simplified.triangleCount * 3);
      pass.end();
      device.queue.submit([encoder.finish()]);
    };

    updateTarget(Number(targetControl.value));
    return {
      updateTarget,
      dispose(): void {
        if (disposed) return;
        disposed = true;
        for (const buffer of allocated) buffer.destroy();
        checker?.destroy();
      },
    };
  } catch (error) {
    for (const buffer of allocated) buffer.destroy();
    checker?.destroy();
    throw error;
  }
}
