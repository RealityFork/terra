import { PUNCTUAL_LIGHTING_WGSL } from '../src/terra/lighting/punctual-lighting.ts';

interface Case {
  readonly name: string; readonly kind: 0 | 1 | 2;
  readonly color: readonly [number, number, number]; readonly intensity: number;
  readonly position: readonly [number, number, number]; readonly range?: number;
  readonly direction: readonly [number, number, number];
  readonly inner: number; readonly outer: number;
  readonly point: readonly [number, number, number];
}
interface Oracle { direction: number[]; attenuation: number; rgb: number[]; }

/** Independent scalar oracle for the test vectors; deliberately does not import the production CPU evaluator. */
function cpuOracle(c: Case): Oracle {
  // Simulate the Float32 values actually packed into the GPU uniform block.
  const lightPosition = c.position.map(Math.fround);
  const point = c.point.map(Math.fround);
  const emissionDirection = c.direction.map(Math.fround);
  const inner = Math.fround(c.inner), outer = Math.fround(c.outer);
  if (c.kind === 0) {
    const d = Math.hypot(...emissionDirection);
    const direction = emissionDirection.map((v) => -v / d);
    return { direction, attenuation: 1, rgb: c.color.map((v) => v * c.intensity) };
  }
  const delta = lightPosition.map((v, i) => v - point[i]!);
  const distance = Math.hypot(...delta);
  const direction = distance === 0 ? [0, 0, 0] : delta.map((v) => v / distance);
  let attenuation = 1 / Math.max(distance * distance, 1e-12);
  if (c.range !== undefined) {
    const q = distance / c.range;
    attenuation *= Math.max(0, Math.min(1, 1 - q * q * q * q));
  }
  if (c.kind === 2) {
    const directionLength = Math.hypot(...emissionDirection);
    const emitted = emissionDirection.map((v) => v / directionLength);
    const ray = direction.map((v) => -v);
    const cosine = distance === 0 ? 1 : Math.max(-1, Math.min(1, emitted.reduce((sum, v, i) => sum + v * ray[i]!, 0)));
    const cross = [
      emitted[1]! * ray[2]! - emitted[2]! * ray[1]!,
      emitted[2]! * ray[0]! - emitted[0]! * ray[2]!,
      emitted[0]! * ray[1]! - emitted[1]! * ray[0]!,
    ];
    const theta = distance === 0 ? 0 : Math.atan2(Math.hypot(...cross), cosine);
    const lo = Math.cos(outer), hi = Math.cos(inner);
    const width = hi - lo;
    const blend = outer - inner > Math.fround(1e-2)
      ? Math.max(0, Math.min(1, (cosine - lo) / width))
      : Math.max(0, Math.min(1, (outer - theta) / (outer - inner)));
    attenuation *= blend * blend;
  }
  return { direction, attenuation, rgb: c.color.map((v) => v * c.intensity * attenuation) };
}
function fixtures(): Case[] {
  return [
    { name: 'directional transformed -Z', kind: 0, color: [0.5, 1, 0.25], intensity: 4, position: [0, 0, 0], direction: [0, 0, -2], inner: 0, outer: Math.PI / 4, point: [100, 3, -2] },
    { name: 'point inverse square and range envelope', kind: 1, color: [0.5, 1, 0.25], intensity: 8, position: [0, 0, 0], range: 4, direction: [0, 0, -1], inner: 0, outer: Math.PI / 4, point: [0, 0, 2] },
    { name: 'point at range cutoff', kind: 1, color: [1, 1, 1], intensity: 2, position: [0, 0, 0], range: 4, direction: [0, 0, -1], inner: 0, outer: Math.PI / 4, point: [0, 0, 4] },
    { name: 'point beyond tiny normal range avoids ratio overflow', kind: 1, color: [1, 1, 1], intensity: 2, position: [0, 0, 0], range: 1e-30, direction: [0, 0, -1], inner: 0, outer: Math.PI / 4, point: [1e18, 0, 0] },
    { name: 'spot inner cone', kind: 2, color: [1, 0.5, 0.25], intensity: 10, position: [0, 0, 0], range: 6, direction: [0, 0, -1], inner: 0, outer: Math.PI / 4, point: [0, 0, -2] },
    { name: 'spot soft transition', kind: 2, color: [1, 1, 1], intensity: 3, position: [0, 0, 0], range: 8, direction: [0, 0, -1], inner: 0, outer: Math.PI / 3, point: [Math.sqrt(3), 0, -3] },
    { name: 'spot outside cone', kind: 2, color: [1, 1, 1], intensity: 3, position: [0, 0, 0], range: 8, direction: [0, 0, -1], inner: 0, outer: Math.PI / 4, point: [3, 0, -1] },
    { name: 'narrow spot cone near axis', kind: 2, color: [1, 0.5, 0.25], intensity: 5, position: [0, 0, 0], direction: [0, 0, -3], inner: 0.0001, outer: 0.0002, point: [2 * Math.sin(0.00015), 0, -2 * Math.cos(0.00015)] },
    { name: 'spot cosine branch above threshold', kind: 2, color: [1, 1, 1], intensity: 2, position: [0, 0, 0], direction: [0, 0, -2], inner: 0.1, outer: 0.111, point: [2 * Math.sin(0.1055), 0, -2 * Math.cos(0.1055)] },
    { name: 'narrow spot cone near 90 degrees', kind: 2, color: [1, 1, 1], intensity: 2, position: [0, 0, 0], range: 4, direction: [0, 0, -1], inner: Math.PI / 2 - 0.0002, outer: Math.PI / 2, point: [3 * Math.sin(Math.PI / 2 - 0.0001), 0, -3 * Math.cos(Math.PI / 2 - 0.0001)] },
    { name: 'point without finite range', kind: 1, color: [0.25, 0.5, 1], intensity: 2, position: [3, 0, 0], direction: [0, 0, -1], inner: 0, outer: Math.PI / 4, point: [0, 0, 0] },
  ];
}
const SHADER = PUNCTUAL_LIGHTING_WGSL + `
struct Params {
  colorIntensity: vec4<f32>,
  positionRange: vec4<f32>,
  emissionInner: vec4<f32>,
  pointOuter: vec4<f32>,
  mode: vec4<u32>,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> results: array<vec4<f32>>;
@compute @workgroup_size(1)
fn evaluate() {
  let result = punctualIncidentFactor(
    params.mode.x,
    params.pointOuter.xyz,
    params.positionRange.xyz,
    params.emissionInner.xyz,
    params.positionRange.w,
    params.emissionInner.w,
    params.pointOuter.w
  );
  results[0] = result;
  results[1] = vec4<f32>(params.colorIntensity.xyz * params.colorIntensity.w * result.w, 0.0);
}
`;
function pack(c: Case): ArrayBuffer {
  const buffer = new ArrayBuffer(80), view = new DataView(buffer);
  const floats = [
    ...c.color, c.intensity,
    ...c.position, c.range ?? 0,
    ...c.direction, c.inner,
    ...c.point, c.outer,
  ];
  floats.forEach((value, i) => view.setFloat32(i * 4, value, true));
  view.setUint32(64, c.kind, true);
  return buffer;
}
function expectClose(actual: number, expected: number, label: string): void {
  if (!Number.isFinite(actual) || Math.abs(actual - expected) > 4e-5 * Math.max(1, Math.abs(expected))) {
    throw new Error(`${label}: GPU=${actual}, CPU=${expected}`);
  }
}

export async function runPunctualLightingGpuTest(): Promise<string> {
  if (!navigator.gpu) throw new Error('navigator.gpu is unavailable');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('no WebGPU adapter');
  const device = await adapter.requestDevice();
  const shader = device.createShaderModule({ label: 'punctual lighting factor helpers', code: SHADER });
  const compilation = await shader.getCompilationInfo();
  const errors = compilation.messages.filter((m) => m.type === 'error');
  if (errors.length) throw new Error(errors.map((e) => `${e.lineNum}:${e.linePos} ${e.message}`).join('\n'));
  const pipeline = device.createComputePipeline({ layout: 'auto', compute: { module: shader, entryPoint: 'evaluate' } });
  const parameterBuffer = device.createBuffer({ size: 80, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  const resultBuffer = device.createBuffer({ size: 32, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
  const readBuffer = device.createBuffer({ size: 32, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const bindGroup = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [
    { binding: 0, resource: { buffer: parameterBuffer } }, { binding: 1, resource: { buffer: resultBuffer } },
  ] });
  const cases = fixtures();
  try {
    for (const c of cases) {
      device.queue.writeBuffer(parameterBuffer, 0, pack(c));
      const encoder = device.createCommandEncoder({ label: c.name });
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipeline); pass.setBindGroup(0, bindGroup); pass.dispatchWorkgroups(1); pass.end();
      encoder.copyBufferToBuffer(resultBuffer, 0, readBuffer, 0, 32);
      device.queue.submit([encoder.finish()]);
      await readBuffer.mapAsync(GPUMapMode.READ);
      const data = new Float32Array(readBuffer.getMappedRange().slice(0));
      readBuffer.unmap();
      const cpu = cpuOracle(c);
      for (let i = 0; i < 3; i++) expectClose(data[i]!, cpu.direction[i]!, `${c.name} direction ${i}`);
      expectClose(data[3]!, cpu.attenuation, `${c.name} attenuation`);
      for (let i = 0; i < 3; i++) expectClose(data[4 + i]!, cpu.rgb[i]!, `${c.name} incident RGB ${i}`);
    }
    return `PASS: GPU WGSL factors match independent CPU oracle for ${cases.length} directional/point/spot cases (inverse square, finite/infinite range, cone core/transition/outside). This validates incident factors only, not PBR, shadows, or viewer integration.`;
  } finally {
    if (readBuffer.mapState === 'mapped') readBuffer.unmap();
    parameterBuffer.destroy(); resultBuffer.destroy(); readBuffer.destroy(); device.destroy();
  }
}
