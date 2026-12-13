import { adaptGltfPunctualLights } from '../src/terra/gltf/lighting/gltf-punctual-light-adapter.ts';
import type { PunctualLighting } from '../src/terra/lighting/punctual-lighting.ts';
import { evaluatePunctualLighting, PUNCTUAL_LIGHTING_WGSL } from '../src/terra/lighting/punctual-lighting.ts';

const result = document.querySelector<HTMLPreElement>('#result')!;
const extension = 'KHR_lights_punctual';
const documentData = {
  extensionsUsed: [extension],
  extensions: { [extension]: { lights: [
    { name: 'rotated directional', type: 'directional', color: [0.8, 0.6, 0.4], intensity: 1.25 },
    { name: 'translated point', type: 'point', color: [0.4, 0.7, 1], intensity: 7, range: 6 },
    { name: 'rotated spot', type: 'spot', color: [1, 0.55, 0.2], intensity: 5, range: 7, spot: { innerConeAngle: 0.15, outerConeAngle: 0.7 } },
  ] } },
  nodes: [
    { extensions: { [extension]: { light: 0 } } },
    { extensions: { [extension]: { light: 1 } } },
    { extensions: { [extension]: { light: 2 } } },
  ],
};
function mat(elements: number[]): Float32Array { return new Float32Array(elements); }
const worldMatrices = [
  // X rotation: local -Z becomes world -Y.
  mat([1,0,0,0, 0,0,-1,0, 0,1,0,0, 5,2,-3,1]),
  mat([1,0,0,0, 0,1,0,0, 0,0,1,0, 2,-1,1,1]),
  // Rotation around Y: local -Z becomes world -X.
  mat([0,0,-1,0, 0,1,0,0, 1,0,0,0, -2,0,1,1]),
];
interface FixtureCase { readonly name: string; readonly light: PunctualLighting; readonly point: readonly [number,number,number]; }
function cases(lights: PunctualLighting[]): FixtureCase[] {
  return [
    { name: 'directional on node 0', light: lights[0]!, point: [0,0,0] },
    { name: 'point on translated node 1', light: lights[1]!, point: [2,-1,3] },
    { name: 'spot on rotated node 2', light: lights[2]!, point: [-4,0,1] },
  ];
}
function packLight(light: PunctualLighting, point: readonly [number,number,number]): ArrayBuffer {
  const buffer = new ArrayBuffer(96);
  const f = new Float32Array(buffer), u = new Uint32Array(buffer);
  f.set([point[0],point[1],point[2],0],0);
  const position = light.type === 'directional' ? [0,0,0] : light.position;
  const range = light.type === 'directional' ? 0 : light.range ?? 0;
  f.set([position[0],position[1],position[2],range],4);
  const emission = light.type === 'directional' || light.type === 'spot' ? light.emissionDirection : [0,0,0];
  const inner = light.type === 'spot' ? light.innerConeAngle : 0;
  f.set([emission[0],emission[1],emission[2],inner],8);
  f.set([light.color[0],light.color[1],light.color[2],light.intensity],12);
  u[16] = light.type === 'directional' ? 0 : light.type === 'point' ? 1 : 2;
  f[20] = light.type === 'spot' ? light.outerConeAngle : 0;
  return buffer;
}
const shader = PUNCTUAL_LIGHTING_WGSL + `
struct Params {
  point: vec4<f32>,
  positionRange: vec4<f32>,
  emissionInner: vec4<f32>,
  colorIntensity: vec4<f32>,
  mode: vec4<u32>,
  cone: vec4<f32>,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> result: array<vec4<f32>>;
@compute @workgroup_size(1) fn evaluate() {
  let lighting = punctualIncidentFactor(params.mode.x, params.point.xyz,
    params.positionRange.xyz, params.emissionInner.xyz, params.positionRange.w,
    params.emissionInner.w, params.cone.x);
  result[0] = lighting;
  result[1] = vec4<f32>(params.colorIntensity.rgb * params.colorIntensity.w * lighting.w, 1.0);
}
`;
function assertClose(actual: number, expected: number, label: string): void {
  if (!Number.isFinite(actual) || Math.abs(actual - expected) > 2e-4 * Math.max(1,Math.abs(expected))) {
    throw new Error(`${label}: GPU ${actual}, CPU ${expected}`);
  }
}
async function run(): Promise<void> {
  if (!navigator.gpu) throw new Error('navigator.gpu unavailable');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('WebGPU adapter unavailable');
  const device = await adapter.requestDevice();
  let uncaptured = '';
  const onUncaptured = (event: Event) => { uncaptured = (event as GPUUncapturedErrorEvent).error.message; };
  device.addEventListener('uncapturederror', onUncaptured);
  void device.lost.then((info) => { if (info.reason !== 'destroyed') uncaptured = `device lost: ${info.message}`; });
  let parameter: GPUBuffer | undefined;
  let output: GPUBuffer | undefined;
  let readback: GPUBuffer | undefined;
  try {
    device.pushErrorScope('validation');
    const module = device.createShaderModule({ label: 'glTF punctual light adapter integration shader', code: shader });
    const info = await module.getCompilationInfo();
    const errors = info.messages.filter((message) => message.type === 'error');
    const pipeline = device.createComputePipeline({ layout: 'auto', compute: { module, entryPoint: 'evaluate' } });
    const validationError = await device.popErrorScope();
    if (errors.length) throw new Error(errors.map((e) => `${e.lineNum}:${e.linePos} ${e.message}`).join('\n'));
    if (validationError) throw new Error(`GPU validation: ${validationError.message}`);

    const lights = adaptGltfPunctualLights(documentData, worldMatrices);
    const testCases = cases(lights);
    parameter = device.createBuffer({ size: 96, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    output = device.createBuffer({ size: 32, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    readback = device.createBuffer({ size: 32, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const bindGroup = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [
      { binding: 0, resource: { buffer: parameter } }, { binding: 1, resource: { buffer: output } },
    ] });
    const lines: string[] = [];
    for (const item of testCases) {
      device.queue.writeBuffer(parameter, 0, packLight(item.light, item.point));
      const encoder = device.createCommandEncoder({ label: item.name });
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipeline); pass.setBindGroup(0, bindGroup); pass.dispatchWorkgroups(1); pass.end();
      encoder.copyBufferToBuffer(output, 0, readback, 0, 32);
      device.queue.submit([encoder.finish()]);
      await readback.mapAsync(GPUMapMode.READ);
      const gpu = new Float32Array(readback.getMappedRange().slice(0));
      readback.unmap();
      if (uncaptured) throw new Error(`Uncaptured GPU error: ${uncaptured}`);
      const cpu = evaluatePunctualLighting(item.light, item.point);
      for (let i=0;i<3;i++) assertClose(gpu[i]!,cpu.directionToLight[i]!,`${item.name} direction[${i}]`);
      assertClose(gpu[3]!,cpu.attenuation,`${item.name} attenuation`);
      for (let i=0;i<3;i++) assertClose(gpu[4+i]!,cpu.incidentRgb[i]!,`${item.name} incidentRgb[${i}]`);
      lines.push(`PASS ${item.name} · attenuation ${gpu[3]}`);
    }
    result.textContent = `PASS · adapter → shared WGSL → GPU readback matches CPU evaluator\n${lines.join('\n')}\nNo viewer integration or runtime readback is performed by this fixture.`;
  } finally {
    device.removeEventListener('uncapturederror', onUncaptured);
    parameter?.destroy(); output?.destroy(); readback?.destroy(); device.destroy();
  }
}
void run().catch((error) => {
  result.textContent = `FAIL · ${String(error)}`;
  result.style.color = '#ff9a9a';
});
