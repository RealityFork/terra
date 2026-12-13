import { parseStaticGLB } from '../../../src/terra/gltf/gltf-static-mesh.ts';
import { writeGltfColor0 } from '../../../src/terra/viewer/materials/viewer-vertex-color.ts';

const status = document.querySelector<HTMLElement>('#status');
if (!status) throw new Error('Missing #status');
const setStatus = (message: string, state: 'running' | 'pass' | 'fail') => {
  status.textContent = message;
  status.dataset.state = state;
};

function makeFixtureGlb(): Uint8Array {
  const bin = new Uint8Array(80);
  const view = new DataView(bin.buffer);
  const positions = [[-1, -1, 0], [1, -1, 0], [0, 1, 0]];
  positions.forEach((p, i) => p.forEach((v, c) => view.setFloat32(i * 12 + c * 4, v, true)));
  const colors8 = [[255, 0, 0, 255], [0, 255, 0, 128], [0, 0, 255, 0]];
  colors8.flat().forEach((v, i) => { bin[36 + i] = v; });
  const colors16 = [[65535, 0, 0, 65535], [0, 65535, 0, 32896], [0, 0, 65535, 0]];
  colors16.flat().forEach((v, i) => view.setUint16(48 + i * 2, v, true));
  bin.set([0, 1, 2], 72);

  const json = {
    asset: { version: '2.0' },
    buffers: [{ byteLength: bin.length }],
    bufferViews: [
      { buffer: 0, byteOffset: 0, byteLength: 36, target: 34962 },
      { buffer: 0, byteOffset: 36, byteLength: 12, target: 34962 },
      { buffer: 0, byteOffset: 48, byteLength: 24, target: 34962 },
      { buffer: 0, byteOffset: 72, byteLength: 3, target: 34963 },
    ],
    accessors: [
      { bufferView: 0, componentType: 5126, count: 3, type: 'VEC3', min: [-1, -1, 0], max: [1, 1, 0] },
      { bufferView: 1, componentType: 5121, normalized: true, count: 3, type: 'VEC4' },
      { bufferView: 2, componentType: 5123, normalized: true, count: 3, type: 'VEC4' },
      { bufferView: 3, componentType: 5121, count: 3, type: 'SCALAR' },
    ],
    meshes: [
      { primitives: [{ attributes: { POSITION: 0, COLOR_0: 1 }, indices: 3 }] },
      { primitives: [{ attributes: { POSITION: 0, COLOR_0: 2 }, indices: 3 }] },
    ],
  };
  const jsonBytes = new TextEncoder().encode(JSON.stringify(json));
  const jsonLength = (jsonBytes.length + 3) & ~3;
  const binLength = (bin.length + 3) & ~3;
  const glb = new Uint8Array(12 + 8 + jsonLength + 8 + binLength);
  const out = new DataView(glb.buffer);
  out.setUint32(0, 0x46546c67, true); out.setUint32(4, 2, true); out.setUint32(8, glb.length, true);
  out.setUint32(12, jsonLength, true); out.setUint32(16, 0x4e4f534a, true);
  glb.fill(0x20, 20, 20 + jsonLength); glb.set(jsonBytes, 20);
  const binHeader = 20 + jsonLength;
  out.setUint32(binHeader, binLength, true); out.setUint32(binHeader + 4, 0x004e4942, true);
  glb.set(bin, binHeader + 8);
  return glb;
}

const vertexShader = `
struct In { @location(0) position: vec3<f32>, @location(1) color: vec4<f32> }
struct Out { @builtin(position) position: vec4<f32>, @location(0) color: vec4<f32> }
@vertex fn vs(i: In) -> Out {
  var o: Out; o.position = vec4<f32>(i.position, 1.0); o.color = i.color; return o;
}
`;
const fragmentShader = `
struct Params { factor: vec4<f32>, modeCutoff: vec4<f32> }
@group(0) @binding(0) var<uniform> p: Params;
@fragment fn fs(i: Out) -> @location(0) vec4<f32> {
  let alpha = i.color.a * p.factor.a;
  if (p.modeCutoff.x > 0.5 && p.modeCutoff.x < 1.5 && alpha < p.modeCutoff.y) { discard; }
  let outAlpha = select(alpha, 1.0, p.modeCutoff.x > 0.5 && p.modeCutoff.x < 1.5);
  return vec4<f32>(i.color.rgb * p.factor.rgb, outAlpha);
}
`;
const clear = [0.1, 0.2, 0.3, 1];
const factor = [0.8, 0.6, 0.4, 0.75];
const cutoff = 0.25;

function uploadBytes(values: Float32Array): Uint8Array<ArrayBuffer> {
  const bytes = new Uint8Array(new ArrayBuffer(values.byteLength));
  bytes.set(new Uint8Array(values.buffer, values.byteOffset, values.byteLength));
  return bytes;
}

function packIndexedFlatTriangle(primitive: ReturnType<typeof parseStaticGLB>['primitives'][number]): Float32Array {
  const color = primitive.attributes.COLOR_0;
  const packed = new Float32Array(primitive.indices.length * 7);
  for (let corner = 0; corner < primitive.indices.length; corner += 1) {
    const sourceVertex = primitive.indices[corner]!;
    const src = sourceVertex * 3;
    const dst = corner * 7;
    packed.set(primitive.positions.subarray(src, src + 3), dst);
    writeGltfColor0(color, sourceVertex, packed, dst + 3);
  }
  return packed;
}

async function render(device: GPUDevice, packed: Float32Array, mode: 'mask' | 'blend'): Promise<Uint8Array> {
  const vertex = device.createBuffer({ size: packed.byteLength, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
  device.queue.writeBuffer(vertex, 0, uploadBytes(packed));
  const uniform = device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  device.queue.writeBuffer(uniform, 0, uploadBytes(new Float32Array([...factor, mode === 'mask' ? 1 : 2, cutoff, 0, 0])));
  const texture = device.createTexture({ size: [8, 8, 1], format: 'rgba8unorm', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC });
  const readback = device.createBuffer({ size: 8 * 256, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const module = device.createShaderModule({ code: vertexShader + fragmentShader });
  const pipeline = device.createRenderPipeline({
    layout: 'auto',
    vertex: { module, entryPoint: 'vs', buffers: [{ arrayStride: 28, attributes: [
      { shaderLocation: 0, offset: 0, format: 'float32x3' }, { shaderLocation: 1, offset: 12, format: 'float32x4' },
    ] }] },
    fragment: { module, entryPoint: 'fs', targets: [{ format: 'rgba8unorm', ...(mode === 'blend' ? { blend: {
      color: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha', operation: 'add' },
      alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
    } } : {}) }] },
    primitive: { topology: 'triangle-list', cullMode: 'none' },
  });
  const bind = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: uniform } }] });
  const encoder = device.createCommandEncoder();
  const pass = encoder.beginRenderPass({ colorAttachments: [{ view: texture.createView(), clearValue: { r: clear[0]!, g: clear[1]!, b: clear[2]!, a: clear[3]! }, loadOp: 'clear', storeOp: 'store' }] });
  pass.setPipeline(pipeline); pass.setBindGroup(0, bind); pass.setVertexBuffer(0, vertex); pass.draw(3); pass.end();
  encoder.copyTextureToBuffer({ texture }, { buffer: readback, bytesPerRow: 256, rowsPerImage: 8 }, [8, 8, 1]);
  device.queue.submit([encoder.finish()]);
  try {
    await readback.mapAsync(GPUMapMode.READ);
    return new Uint8Array(readback.getMappedRange()).slice(4 * 256 + 4 * 4, 4 * 256 + 4 * 4 + 4);
  } finally {
    if (readback.mapState === 'mapped') readback.unmap();
    vertex.destroy(); uniform.destroy(); texture.destroy(); readback.destroy();
  }
}

function barycentricAtSample(): [number, number, number] {
  // Pixel center (4.5,4.5) on an 8x8 viewport maps to NDC (0.125,-0.125).
  const c = 0.4375;
  const b = 0.34375;
  return [1 - b - c, b, c];
}
function expectedColor(colors: number[][], mode: 'mask' | 'blend'): number[] {
  const weights = barycentricAtSample();
  const vertex = [0, 1, 2, 3].map((channel) => weights.reduce((sum, w, i) => sum + w * colors[i]![channel]!, 0));
  const alpha = vertex[3]! * factor[3]!;
  if (mode === 'mask' && alpha < cutoff) return clear.map((v) => Math.round(v * 255));
  const rgb = [0, 1, 2].map((channel) => vertex[channel]! * factor[channel]!);
  if (mode === 'mask') return [...rgb.map((v) => Math.round(v * 255)), 255];
  return [...rgb.map((v, c) => Math.round((v * alpha + clear[c]! * (1 - alpha)) * 255)), Math.round((alpha + clear[3]! * (1 - alpha)) * 255)];
}
function checkPixel(got: Uint8Array, expected: number[], label: string): void {
  got.forEach((value, i) => { if (Math.abs(value - expected[i]!) > 3) throw new Error(`${label} channel ${i}: got ${value}, expected ${expected[i]}`); });
}

async function run(): Promise<void> {
  if (!navigator.gpu) throw new Error('WebGPU is unavailable');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('No WebGPU adapter');
  const device = await adapter.requestDevice();
  try {
    const parsed = parseStaticGLB(makeFixtureGlb());
    if (parsed.primitives.length !== 2) throw new Error('Expected two indexed COLOR_0 triangles');
    const maxima = [255, 65535];
    for (let i = 0; i < parsed.primitives.length; i += 1) {
      const primitive = parsed.primitives[i]!;
      if (primitive.normals !== null || primitive.indices.length !== 3) throw new Error('Fixture must remain indexed and have no NORMAL');
      const expectedColors = (i === 0
        ? [[255, 0, 0, 255], [0, 255, 0, 128], [0, 0, 255, 0]]
        : [[65535, 0, 0, 65535], [0, 65535, 0, 32896], [0, 0, 65535, 0]])
        .map((row) => row.map((v) => v / maxima[i]!));
      const packed = packIndexedFlatTriangle(primitive);
      for (const mode of ['mask', 'blend'] as const) {
        const got = await render(device, packed, mode);
        checkPixel(got, expectedColor(expectedColors, mode), `COLOR_0 ${maxima[i]} ${mode}`);
      }
    }
    setStatus('PASS · generated GLB normalized U8/U16 accessors decoded; indexed no-normal triangle packed by this fixture; interpolated MASK/BLEND readback matches CPU barycentric oracle.', 'pass');
  } finally { device.destroy(); }
}

setStatus('Running normalized COLOR_0 GLB GPU integration check…', 'running');
void run().catch((error: unknown) => setStatus(`FAIL · ${error instanceof Error ? error.message : String(error)}`, 'fail'));
