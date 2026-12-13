import { PUNCTUAL_LIGHTING_WGSL } from '../src/terra/lighting/punctual-lighting.ts';
import { packSceneUniform } from './terra-punctual-lighting-demo-uniform.ts';

const result = document.querySelector<HTMLPreElement>('#result')!;
const shaderCode = PUNCTUAL_LIGHTING_WGSL + `
struct Scene {
  viewProjection: mat4x4<f32>,
  lightPositionRange: vec4<f32>,
  emissionInner: vec4<f32>,
  colorIntensity: vec4<f32>,
  mode: vec4<u32>,
  outerAmbient: vec4<f32>,
};
@group(0) @binding(0) var<uniform> scene: Scene;
@group(0) @binding(1) var<storage, read_write> output: array<f32>;
@compute @workgroup_size(1) fn checkSpot() {
  let lit = punctualIncidentFactor(
    scene.mode.x, vec3<f32>(0.0, 0.0, -2.0), scene.lightPositionRange.xyz,
    scene.emissionInner.xyz, scene.lightPositionRange.w,
    scene.emissionInner.w, scene.outerAmbient.x
  );
  output[0] = max(dot(vec3<f32>(0.0, 0.0, 1.0), lit.xyz), 0.0) * lit.w * scene.colorIntensity.w;
  let cutoff = punctualIncidentFactor(
    scene.mode.x, vec3<f32>(0.0, 0.0, -8.0), scene.lightPositionRange.xyz,
    scene.emissionInner.xyz, scene.lightPositionRange.w,
    scene.emissionInner.w, scene.outerAmbient.x
  );
  output[1] = max(dot(vec3<f32>(0.0, 0.0, 1.0), cutoff.xyz), 0.0) * cutoff.w * scene.colorIntensity.w;
}
`;

function assertClose(actual: number, expected: number, label: string): void {
  if (!Number.isFinite(actual) || Math.abs(actual - expected) > 2e-4 * Math.max(1, Math.abs(expected))) {
    throw new Error(`${label}: expected ${expected}, got ${actual}`);
  }
}
async function run(): Promise<void> {
  if (!navigator.gpu) throw new Error('navigator.gpu unavailable');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('WebGPU adapter unavailable');
  const device = await adapter.requestDevice();
  let uncapturedError = '';
  const onUncaptured = (event: Event) => {
    uncapturedError = (event as GPUUncapturedErrorEvent).error.message;
  };
  device.addEventListener('uncapturederror', onUncaptured);
  try {
    device.pushErrorScope('validation');
    const module = device.createShaderModule({ label: 'spot packing readback helper', code: shaderCode });
    const info = await module.getCompilationInfo();
    const shaderErrors = info.messages.filter((m) => m.type === 'error');
    if (shaderErrors.length) throw new Error(shaderErrors.map((m) => `${m.lineNum}:${m.linePos} ${m.message}`).join('\n'));
    const pipeline = device.createComputePipeline({ layout: 'auto', compute: { module, entryPoint: 'checkSpot' } });
    const scopeError = await device.popErrorScope();
    if (scopeError) throw new Error(`Validation error: ${scopeError.message}`);

    const uniform = packSceneUniform({
      viewProjection: new Float32Array([1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]),
      lightPositionRange: [0,0,0,8],
      emissionInner: [0,0,-1,0.2],
      colorIntensity: [1,1,1,8],
      mode: 2,
      outerAngle: 0.6,
      ambient: 0.075,
    });
    const uniformBuffer = device.createBuffer({ size: 144, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const outputBuffer = device.createBuffer({ size: 8, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const readBuffer = device.createBuffer({ size: 8, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const group = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [
      { binding: 0, resource: { buffer: uniformBuffer } }, { binding: 1, resource: { buffer: outputBuffer } },
    ] });
    device.queue.writeBuffer(uniformBuffer, 0, uniform);
    const encoder = device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipeline); pass.setBindGroup(0, group); pass.dispatchWorkgroups(1); pass.end();
    encoder.copyBufferToBuffer(outputBuffer, 0, readBuffer, 0, 8);
    device.queue.submit([encoder.finish()]);
    await readBuffer.mapAsync(GPUMapMode.READ);
    const values = Array.from(new Float32Array(readBuffer.getMappedRange().slice(0)));
    readBuffer.unmap();
    if (uncapturedError) throw new Error(`Uncaptured GPU error: ${uncapturedError}`);
    assertClose(values[0]!, 1.9921875, 'lit spot direct response');
    assertClose(values[1]!, 0, 'spot range cutoff');
    uniformBuffer.destroy(); outputBuffer.destroy(); readBuffer.destroy();
    result.textContent = `PASS · lit spot = ${values[0]} (expected 1.9921875) · at range cutoff = ${values[1]} (expected 0)\nUses packed mode + outerConeAngle fields and shared punctualIncidentFactor WGSL.`;
  } finally {
    device.removeEventListener('uncapturederror', onUncaptured);
    device.destroy();
  }
}
void run().catch((error) => {
  result.textContent = `FAIL · ${String(error)}`;
  result.style.color = '#ff9a9a';
});
