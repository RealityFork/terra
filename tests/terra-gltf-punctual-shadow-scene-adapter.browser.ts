import { buildTerraPunctualLightAnimatedDemoGlb } from './support/terra/fixtures/gltf-punctual-light-demo-fixture.ts';
import { createTerraPunctualShadowSceneAdapter, type TerraPunctualShadowSceneFrame } from '../src/terra/gltf/lighting/gltf-punctual-shadow-scene-adapter.ts';
import { planTerraPunctualShadowViewerFrame } from '../src/terra/gltf/lighting/gltf-punctual-shadow-viewer-planner.ts';
import type { TerraPunctualViewerModeState } from '../src/terra/gltf/lighting/gltf-punctual-light-viewer-integration.ts';

const result = document.querySelector<HTMLPreElement>('#result')!;
const FRAME_SIZE = 64;
function fail(message: string): never { throw new Error(message); }
function check(condition: unknown, message: string): asserts condition { if (!condition) fail(message); }
function bytesOf(source: ArrayBufferView): Uint8Array<ArrayBuffer> {
  const bytes = new Uint8Array(new ArrayBuffer(source.byteLength));
  bytes.set(new Uint8Array(source.buffer, source.byteOffset, source.byteLength));
  return bytes;
}
function makeBuffer(device: GPUDevice, owned: GPUBuffer[], label: string, source: ArrayBufferView, usage: GPUBufferUsageFlags): GPUBuffer {
  const input = bytesOf(source), size = Math.ceil(input.byteLength / 4) * 4;
  const padded = new Uint8Array(new ArrayBuffer(size)); padded.set(input);
  const buffer = device.createBuffer({ label, size, usage: usage | GPUBufferUsage.COPY_DST });
  owned.push(buffer); device.queue.writeBuffer(buffer, 0, padded); return buffer;
}
function matrixProduct(a: ArrayLike<number>, b: ArrayLike<number>): number[] {
  const out = new Array<number>(16).fill(0);
  for (let column = 0; column < 4; column++) for (let row = 0; row < 4; row++) {
    for (let k = 0; k < 4; k++) out[column * 4 + row]! += a[k * 4 + row]! * b[column * 4 + k]!;
  }
  return out;
}
function transform(matrix: ArrayLike<number>, point: ArrayLike<number>): number[] {
  const out = new Array<number>(4).fill(0);
  for (let row = 0; row < 4; row++) for (let k = 0; k < 4; k++) out[row]! += matrix[k * 4 + row]! * point[k]!;
  return out;
}
function close(actual: number, expected: number, label: string, tolerance = 1e-4): void {
  if (!Number.isFinite(actual) || Math.abs(actual - expected) > tolerance * Math.max(1, Math.abs(expected))) {
    fail(label + ': GPU ' + actual + ', CPU ' + expected);
  }
}
function matrixBufferData(model: readonly number[], viewProjection: ArrayLike<number>): Float32Array {
  const data = new Float32Array(32);
  data.set(model, 0); for (let i = 0; i < 16; i++) data[16 + i] = viewProjection[i]!;
  return data;
}
function selectedProbeData(frame: TerraPunctualShadowSceneFrame, model: readonly number[], viewProjection: ArrayLike<number>, vertex: ArrayLike<number>): ArrayBuffer {
  const buffer = new ArrayBuffer(160);
  const floats = new Float32Array(buffer), words = new Uint32Array(buffer);
  floats.set(model, 0); for (let i = 0; i < 16; i++) floats[16 + i] = viewProjection[i]!;
  words[32] = frame.selectedLightIndex!; words[33] = frame.selectedNodeIndex!;
  words[34] = frame.sceneGeneration; words[35] = frame.frameVersion;
  floats.set([vertex[0]!, vertex[1]!, vertex[2]!, 1], 36);
  return buffer;
}
async function run(): Promise<void> {
  if (!navigator.gpu) fail('navigator.gpu unavailable');
  const gpuAdapter = await navigator.gpu.requestAdapter(); if (!gpuAdapter) fail('WebGPU adapter unavailable');
  const device = await gpuAdapter.requestDevice();
  const owned: GPUBuffer[] = [];
  let adapter: Awaited<ReturnType<typeof createTerraPunctualShadowSceneAdapter>> | undefined;
  let uncaptured = '';
  const onError = (event: Event) => { uncaptured = (event as GPUUncapturedErrorEvent).error.message; };
  device.addEventListener('uncapturederror', onError);
  try {
    adapter = await createTerraPunctualShadowSceneAdapter(device, buildTerraPunctualLightAnimatedDemoGlb(), { mapDimension: FRAME_SIZE });
    const depthModule = device.createShaderModule({ label: 'selected punctual caster depth shader', code: `
struct Camera { model:mat4x4<f32>, viewProjection:mat4x4<f32> }
@group(0) @binding(0) var<uniform> camera:Camera;
struct VertexIn { @location(0) position:vec3<f32> }
@vertex fn vs(input:VertexIn)->@builtin(position) vec4<f32> {
 return camera.viewProjection*camera.model*vec4<f32>(input.position,1.0);
}
` });
    const depthInfo = await depthModule.getCompilationInfo();
    const depthErrors = depthInfo.messages.filter(message => message.type === 'error');
    if (depthErrors.length) fail('depth WGSL: ' + depthErrors.map(message => message.message).join('\n'));
    device.pushErrorScope('validation');
    let depthPipeline: GPURenderPipeline | undefined, depthError: unknown;
    try {
      depthPipeline = device.createRenderPipeline({
        label: 'punctual shadow scene adapter depth-only pipeline', layout: 'auto',
        vertex: { module: depthModule, entryPoint: 'vs', buffers: [{ arrayStride: 12, stepMode: 'vertex', attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x3' }] }] },
        primitive: { topology: 'triangle-list', cullMode: 'none' },
        depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'less' },
      });
    } catch (error) { depthError = error; }
    const validation = await device.popErrorScope();
    if (depthError) fail('depth pipeline: ' + String(depthError));
    if (validation) fail('depth pipeline validation: ' + validation.message);
    check(depthPipeline, 'depth pipeline missing');

    const probeModule = device.createShaderModule({ label: 'scene adapter frame/light readback', code: `
struct LightData { positionRange:vec4<f32>, emissionInner:vec4<f32>, colorIntensity:vec4<f32>, mode:vec4<u32>, cone:vec4<f32> }
struct LightBufferData { header:vec4<u32>, lights:array<LightData> }
struct Probe { model:mat4x4<f32>, viewProjection:mat4x4<f32>, frameKey:vec4<u32>, vertex:vec4<f32> }
@group(0) @binding(0) var<storage,read> lightBuffer:LightBufferData;
@group(0) @binding(1) var<uniform> probe:Probe;
@group(0) @binding(2) var<storage,read_write> output:array<vec4<f32>>;
@compute @workgroup_size(1) fn evaluate() {
 let light=lightBuffer.lights[probe.frameKey.x];
 output[0]=vec4<f32>(light.positionRange.xyz,f32(light.mode.x));
 output[1]=probe.viewProjection*probe.model*probe.vertex;
 output[2]=vec4<f32>(f32(probe.frameKey.y),f32(probe.frameKey.z),f32(probe.frameKey.w),f32(lightBuffer.header.x));
}
` });
    const probeInfo = await probeModule.getCompilationInfo();
    const probeErrors = probeInfo.messages.filter(message => message.type === 'error');
    if (probeErrors.length) fail('probe WGSL: ' + probeErrors.map(message => message.message).join('\n'));
    device.pushErrorScope('validation');
    let probePipeline: GPUComputePipeline | undefined, probeError: unknown;
    try { probePipeline = device.createComputePipeline({ label: 'selected light/frame probe', layout: 'auto', compute: { module: probeModule, entryPoint: 'evaluate' } }); }
    catch (error) { probeError = error; }
    const probeValidation = await device.popErrorScope();
    if (probeError) fail('probe pipeline: ' + String(probeError));
    if (probeValidation) fail('probe pipeline validation: ' + probeValidation.message);
    check(probePipeline, 'probe pipeline missing');

    const viewerModes: TerraPunctualViewerModeState = {
      directPbrEnabled: true, directionalShadowActive: false, cascadedShadowActive: false,
      ssaoActive: false, clusterActive: false, workgroupCompactActive: false,
      skinningActive: false, morphActive: false, mirrorWindingCompatible: true,
      hizActive: false, specularIblActive: false, attributeAwareLodActive: false,
    };
    const verifyFrame = async (frame: TerraPunctualShadowSceneFrame, expectedKind: 'point' | 'spot', mode: number) => {
      check(frame.mode === 'shadow-ready', expectedKind + ' frame fell back: ' + frame.reason);
      check(frame.map?.kind === expectedKind, expectedKind + ' map kind mismatch');
      check(frame.casters.length > 0 && frame.lightBuffer, 'selected scene frame lacks caster/light resources');
      const plan = planTerraPunctualShadowViewerFrame({
        requested: true, modes: viewerModes,
        mainFrame: { lightingMode: 'punctual-direct', sceneGeneration: frame.sceneGeneration,
          frameVersion: frame.frameVersion, lightBuffer: frame.lightBuffer,
          selectedNodeWorldMatrix: frame.selectedNodeWorldMatrix },
        shadowFrame: frame, selectedLightIndex: frame.selectedLightIndex, selectedNodeIndex: frame.selectedNodeIndex,
      });
      check(plan.mode === 'selected-shadow', expectedKind + ' viewer plan did not select its exact frame: ' + plan.reason);
      check(plan.kind === expectedKind && plan.shaderVariant?.kind === expectedKind, expectedKind + ' shader variant mismatch');
      check(plan.map === frame.map, expectedKind + ' viewer plan changed the borrowed map target');
      const pointMatrix = expectedKind === 'point' ? frame.pointFrame!.faceViewProjections[0]! : frame.spotFrame!.lightViewProjection;
      const target = frame.map.target;
      const casterBuffers = frame.casters.map((caster, index) => ({
        vertex: makeBuffer(device, owned, expectedKind + ' caster vertices ' + index, caster.positions, GPUBufferUsage.VERTEX),
        index: makeBuffer(device, owned, expectedKind + ' caster indices ' + index, caster.indices, GPUBufferUsage.INDEX),
        uniform: makeBuffer(device, owned, expectedKind + ' caster transform ' + index,
          matrixBufferData(caster.worldMatrix, pointMatrix), GPUBufferUsage.UNIFORM),
        indexCount: caster.indices.length,
        model: caster.worldMatrix,
        vertex0: [caster.positions[0]!, caster.positions[1]!, caster.positions[2]!, 1],
      }));
      const depthEncoder = device.createCommandEncoder({ label: expectedKind + ' GLB caster depth submission' });
      const views = expectedKind === 'point'
        ? frame.map.target.faceViews
        : [frame.map.target.view];
      for (const view of views) {
        const pass = depthEncoder.beginRenderPass({ colorAttachments: [], depthStencilAttachment: {
          view, depthClearValue: 1, depthLoadOp: 'clear', depthStoreOp: 'store',
        } });
        pass.setPipeline(depthPipeline!);
        for (const caster of casterBuffers) {
          const bindGroup = device.createBindGroup({ layout: depthPipeline!.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: caster.uniform } }] });
          pass.setBindGroup(0, bindGroup); pass.setVertexBuffer(0, caster.vertex);
          pass.setIndexBuffer(caster.index, 'uint32'); pass.drawIndexed(caster.indexCount);
        }
        pass.end();
      }

      const caster = casterBuffers[0]!;
      const probeUniform = makeBuffer(device, owned, expectedKind + ' selected frame probe data',
        new Uint8Array(selectedProbeData(frame, caster.model, pointMatrix, caster.vertex0)), GPUBufferUsage.UNIFORM);
      const output = device.createBuffer({ label: expectedKind + ' selected frame output', size: 48, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC }); owned.push(output);
      const readback = device.createBuffer({ label: expectedKind + ' selected frame readback', size: 48, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }); owned.push(readback);
      const bindGroup = device.createBindGroup({ layout: probePipeline!.getBindGroupLayout(0), entries: [
        { binding: 0, resource: { buffer: frame.lightBuffer.buffer } },
        { binding: 1, resource: { buffer: probeUniform } },
        { binding: 2, resource: { buffer: output } },
      ] });
      const compute = depthEncoder.beginComputePass({ label: expectedKind + ' selected frame readback' });
      compute.setPipeline(probePipeline!); compute.setBindGroup(0, bindGroup); compute.dispatchWorkgroups(1); compute.end();
      depthEncoder.copyBufferToBuffer(output, 0, readback, 0, 48);
      device.queue.submit([depthEncoder.finish()]);
      await device.queue.onSubmittedWorkDone();
      await readback.mapAsync(GPUMapMode.READ);
      const gpuFloats = new Float32Array(readback.getMappedRange().slice(0));
      readback.unmap();
      const lights = frame.lights!;
      const selected = lights[frame.selectedLightIndex!]!;
      check(selected.type === expectedKind, 'CPU selected source type mismatch');
      const world = transform(caster.model, caster.vertex0);
      const clip = transform(pointMatrix, world);
      close(gpuFloats[0]!, selected.position[0], expectedKind + ' selected light x');
      close(gpuFloats[1]!, selected.position[1], expectedKind + ' selected light y');
      close(gpuFloats[2]!, selected.position[2], expectedKind + ' selected light z');
      close(gpuFloats[3]!, mode, expectedKind + ' selected kind tag');
      for (let i = 0; i < 4; i++) close(gpuFloats[4 + i]!, clip[i]!, expectedKind + ' caster clip ' + i);
      close(gpuFloats[8]!, frame.selectedNodeIndex!, expectedKind + ' selected node key', 0);
      close(gpuFloats[9]!, frame.frameVersion, expectedKind + ' frame version key', 0);
      close(gpuFloats[10]!, frame.sceneGeneration, expectedKind + ' scene generation key', 0);
      close(gpuFloats[11]!, frame.lightBuffer.lightCount, expectedKind + ' packed active light count', 0);
      owned.splice(owned.indexOf(readback), 1); readback.destroy();
      return expectedKind + ' frame ' + frame.frameVersion + ': node ' + frame.selectedNodeIndex + ', active lights ' + frame.lightBuffer.lightCount +
        ', rendered casters ' + frame.casters.length + ', GPU clip [' + Array.from(gpuFloats.slice(4, 8)).map(v => v.toFixed(4)).join(', ') + ']';
    };

    const point = await adapter.updateFrame({ sceneGeneration: 17, frameVersion: 1, selectedLightIndex: 1, selectedNodeIndex: 3, timeSeconds: 0.5 });
    const pointLine = await verifyFrame(point, 'point', 1);
    const spot = await adapter.updateFrame({ sceneGeneration: 17, frameVersion: 2, selectedLightIndex: 2, selectedNodeIndex: 4, timeSeconds: 1 });
    const spotLine = await verifyFrame(spot, 'spot', 2);
    const mismatch = await adapter.updateFrame({ sceneGeneration: 17, frameVersion: 3, selectedLightIndex: 1, selectedNodeIndex: 4, timeSeconds: 1 });
    check(mismatch.mode === 'baseline' && mismatch.map === undefined, 'mismatched selected node must fail open');
    if (uncaptured) fail('uncaptured GPU error: ' + uncaptured);
    result.textContent = 'PASS — generated animated GLB → selected-scene adapter → OPAQUE caster depth render → GPU readback. ' +
      pointLine + '\n' + spotLine + '\nMismatched node selected the baseline path. This checks the adapter and shadow-map bindings only; it is not viewer integration or a performance claim.';
  } finally {
    try { await device.queue.onSubmittedWorkDone(); } catch { /* device loss */ }
    for (const buffer of owned) { try { buffer.destroy(); } catch { /* cleanup */ } }
    try { await adapter?.dispose(); } catch { /* cleanup */ }
    device.removeEventListener('uncapturederror', onError);
    try { device.destroy(); } catch { /* cleanup */ }
  }
}
void run().catch(error => { result.textContent = 'FAIL — ' + (error instanceof Error ? error.stack ?? error.message : String(error)); });
