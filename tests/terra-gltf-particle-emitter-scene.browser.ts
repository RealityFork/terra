import { createTerraParticleEmitter } from '../src/terra/particles/particle-emitter-config.ts';
import { decodeTerraParticles } from '../src/terra/particles/particle-gpu.ts';
import {
  createTerraGltfParticleEmitterScene,
  TERRA_PARTICLE_EMITTER_GLTF_EXTENSION,
} from '../src/terra/gltf/gltf-particle-emitter-scene.ts';

const report = document.querySelector<HTMLPreElement>('#result')!;
const FLOAT_EPSILON = 5e-5;
const PARTICLE_BYTES = 48;

const configs = [
  {
    seed: 17, shape: 'point', origin: [0.25,0,0], radius: 0, direction: [0,1,0],
    speed: { min: 2, max: 2 }, lifetime: { min: 4, max: 4 },
  },
  {
    seed: 23, shape: 'point', origin: [0,1,0], radius: 0, direction: [0,0,1],
    speed: { min: 3, max: 3 }, lifetime: { min: 5, max: 5 },
  },
] as const;

function makeGlb(): Uint8Array {
  const document = {
    asset: { version: '2.0' },
    extensionsUsed: [TERRA_PARTICLE_EMITTER_GLTF_EXTENSION],
    extensionsRequired: [TERRA_PARTICLE_EMITTER_GLTF_EXTENSION],
    extensions: {},
    nodes: [
      { name: 'moving parent', translation: [2,0,0], children: [1] },
      { name: 'local point emitter', translation: [1,0,0],
        extensions: { [TERRA_PARTICLE_EMITTER_GLTF_EXTENSION]: { capacity: 4, batchCapacity: 2, config: configs[0] } } },
      { name: 'independent point emitter', translation: [-2,0,0],
        extensions: { [TERRA_PARTICLE_EMITTER_GLTF_EXTENSION]: { capacity: 3, batchCapacity: 1, config: configs[1] } } },
    ],
    scenes: [{ nodes: [0,2] }],
    scene: 0,
  };
  const json = new TextEncoder().encode(JSON.stringify(document));
  const jsonLength = Math.ceil(json.byteLength / 4) * 4;
  const total = 20 + jsonLength;
  const bytes = new Uint8Array(total);
  const view = new DataView(bytes.buffer);
  view.setUint32(0, 0x46546c67, true);
  view.setUint32(4, 2, true);
  view.setUint32(8, total, true);
  view.setUint32(12, jsonLength, true);
  view.setUint32(16, 0x4e4f534a, true);
  bytes.fill(0x20, 20, total);
  bytes.set(json, 20);
  return bytes;
}

function check(condition: unknown, message: string): asserts condition {
  if (!condition) throw new Error(message);
}
function near(actual: number, expected: number, label: string): void {
  check(Number.isFinite(actual), label + ' is not finite: ' + actual);
  check(Math.abs(actual - expected) <= FLOAT_EPSILON * Math.max(1, Math.abs(expected)),
    label + ': expected ' + expected + ', got ' + actual);
}
function transformPoint(matrix: readonly number[], point: readonly number[]): [number, number, number] {
  return [
    matrix[0]!*point[0]! + matrix[4]!*point[1]! + matrix[8]!*point[2]! + matrix[12]!,
    matrix[1]!*point[0]! + matrix[5]!*point[1]! + matrix[9]!*point[2]! + matrix[13]!,
    matrix[2]!*point[0]! + matrix[6]!*point[1]! + matrix[10]!*point[2]! + matrix[14]!,
  ];
}
async function readParticles(
  device: GPUDevice,
  buffer: GPUBuffer,
  capacity: number,
  ownedBuffers: GPUBuffer[],
) {
  const staging = device.createBuffer({
    label: 'particle emitter scene one-shot diagnostic readback',
    size: capacity * PARTICLE_BYTES,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  ownedBuffers.push(staging);
  const encoder = device.createCommandEncoder({ label: 'read all selected scene emitter states once' });
  encoder.copyBufferToBuffer(buffer, 0, staging, 0, capacity * PARTICLE_BYTES);
  device.queue.submit([encoder.finish()]);
  await staging.mapAsync(GPUMapMode.READ);
  const copy = staging.getMappedRange().slice(0);
  staging.unmap();
  return decodeTerraParticles(copy, capacity);
}

async function run(): Promise<void> {
  if (!navigator.gpu) throw new Error('navigator.gpu unavailable');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('WebGPU adapter unavailable');
  const device = await adapter.requestDevice();
  let scene: Awaited<ReturnType<typeof createTerraGltfParticleEmitterScene>> | undefined;
  const staging: GPUBuffer[] = [];
  let uncaptured = '';
  const onError = (event: Event) => { uncaptured = (event as GPUUncapturedErrorEvent).error.message; };
  device.addEventListener('uncapturederror', onError);
  void device.lost.then(info => {
    if (info.reason !== 'destroyed') uncaptured = 'device lost: ' + info.message;
  });
  try {
    scene = await createTerraGltfParticleEmitterScene(device, makeGlb());
    check(scene.status === 'ready', 'scene controller did not become ready: ' + scene.reason);
    const initial = scene.updateFrame();
    check(initial.mode === 'particle-emitters', 'selected scene emitter bindings unavailable');
    check(initial.emitters.length === 2, 'expected two selected node-bound emitters');
    check(initial.emitters[0]!.nodeIndex === 1 && initial.emitters[1]!.nodeIndex === 2, 'node binding order/index mismatch');
    near(initial.emitters[0]!.worldMatrix[12]!, 3, 'hierarchical emitter A world x');
    near(initial.emitters[1]!.worldMatrix[12]!, -2, 'emitter B world x');

    const submitted = scene.step(0, new Map([[1,2],[2,1]]));
    check(submitted === 2, 'one GPU step was not submitted for each emitter');
    const states = await Promise.all(initial.emitters.map(binding =>
      readParticles(device, binding.stateBuffer, binding.capacity, staging),
    ));
    const cpu = configs.map(config => createTerraParticleEmitter(config));
    for (let index = 0; index < 2; index++) {
      const binding = initial.emitters[index]!;
      const expectedCount = index === 0 ? 2 : 1;
      for (let slot = 0; slot < binding.capacity; slot++) {
        const particle = states[index]![slot]!;
        if (slot >= expectedCount) {
          check(!particle.active, 'unspawned slot should remain inactive');
          continue;
        }
        const sample = cpu[index]!.sample(slot);
        for (let axis = 0; axis < 3; axis++) {
          near(particle.position[axis]!, sample.position[axis]!, 'emitter ' + index + ' local position ' + axis);
          near(particle.velocity[axis]!, sample.velocity[axis]!, 'emitter ' + index + ' local velocity ' + axis);
        }
        near(particle.age, 0, 'particle age');
        near(particle.lifetime, sample.lifetime, 'particle lifetime');
        check(particle.active, 'spawned particle must be active');
        check(particle.emissionId === slot, 'emitter-local emission sequence mismatch');
      }
    }

    const firstWorld = transformPoint(initial.emitters[0]!.worldMatrix, states[0]![0]!.position);
    near(firstWorld[0], 3.25, 'rendered world position from local emitter A');
    near(firstWorld[1], 0, 'rendered world position A y');
    near(firstWorld[2], 0, 'rendered world position A z');

    scene.importedScene!.getNode(0)!.setLocalMatrix(new Float32Array([
      1,0,0,0, 0,1,0,0, 0,0,1,0, 7,0,0,1,
    ]));
    const moved = scene.updateFrame();
    check(moved.mode === 'particle-emitters', 'moved node transform should remain valid');
    near(moved.emitters[0]!.worldMatrix[12]!, 8, 'moved parent world x');
    const movedWorld = transformPoint(moved.emitters[0]!.worldMatrix, states[0]![0]!.position);
    near(movedWorld[0], 8.25, 'same local particle under moved emitter node');
    check(uncaptured === '', 'uncaptured GPU error: ' + uncaptured);

    report.textContent = [
      'PASS · selected GLB scene → two independent GPU emitter simulations → one diagnostic state readback.',
      'Emitter node indices: 1 and 2; initial world X: 3 and -2; moved parent world X: 8.',
      'Local particle state matches CPU emitter oracle; applying returned node matrices yields the expected world positions.',
      'This fixture checks an experimental Terra extension only. Particles remain node-local. No viewer rendering, realtime, or performance claim.',
    ].join('\n');
  } finally {
    for (const buffer of staging) {
      try { if (buffer.mapState === 'mapped') buffer.unmap(); } catch { /* cleanup continues */ }
      try { buffer.destroy(); } catch { /* cleanup continues */ }
    }
    scene?.dispose();
    device.removeEventListener('uncapturederror', onError);
    device.destroy();
  }
}

void run().catch(error => {
  report.textContent = 'FAIL · ' + (error instanceof Error ? error.stack ?? error.message : String(error));
  report.style.color = '#ff9292';
});
