import {
  createTerraPbrMaterial, createTerraSphere, Node, type TerraSceneAssetHandle,
} from '@realityfork/terra/render';
import type { Scene } from './stage';
import { galaxy, winding } from './galaxy';

// The material bands overlap. Their stars remain in the same order in the GPU pose buffer.
const colors = [
  [1,.89,.56], [1,.63,.24], [1,.81,.62], [1,.44,.55],
  [.55,.64,1], [.28,.69,1], [.28,.43,1], [.73,.82,1],
];
const perBand = 4096;
const count = perBand * colors.length;

// A procedural spiral, not an N-body solver. Each invocation writes translation and scale.
// Hash the stable instance index so animation and seeking never regenerate the star field.
const code = /* wgsl */ `${winding}
struct Stars { motion: vec4f, eye: vec4f }
@group(0) @binding(0) var<uniform> stars: Stars;
@group(0) @binding(1) var<storage, read_write> poses: array<vec4f>;

fn random(seed: u32) -> f32 {
  var n = seed * 747796405u + 2891336453u;
  n = ((n >> ((n >> 28u) + 4u)) ^ n) * 277803737u;
  return f32((n >> 22u) ^ n) / 4294967296.0;
}

@compute @workgroup_size(64)
fn orbit(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= arrayLength(&poses)) { return; }
  let s = i * 11u;
  let params = stars.motion;
  let band = f32(i) / params.z;
  let d = abs(band + 0.22 * (random(s) + random(s+1u) - 1.0));
  let radius = d * 6.4;
  let core = exp(-7.0 * d);
  let arm = f32(i % 3u) * 2.0943951;
  let scatter = random(s+2u) + random(s+3u) + random(s+4u) - 1.5;
  let haze = select(0.,2.8,random(s+5u) < .085);
  let a = arm + windingAt(d,params.x)
        + scatter * (.14 + core * 4. + haze + params.y * .96);
  let height = (random(s+6u) + random(s+7u) - 1.) * (.23 + core + haze * .78 + params.y * d);
  let brightness = pow(random(s+8u), 14.);
  let size = (.005 + .022 * brightness) * (1. + .24 * sin(params.x * 2. + 25. * random(s+9u)))
           * (1. - .54 * params.w);
  let p = vec3f(radius * cos(a), height, radius * sin(a));
  // Cap angular diameter on close passes through a swarm.
  poses[i] = vec4f(p, min(size, .0036 * distance(p,stars.eye.xyz)));
}`;

export function createScene(): Scene {
  let spread = .24, clock = 0, launch = 4, dive = 0;
  const action = {
    label: 'Fly through', status: '', disabled: false,
    run() {
      const elapsed = clock - launch;
      if (elapsed < 0 || elapsed >= 14) launch = clock;
      else launch = clock - (14 - elapsed);
    },
  };
  return {
    groups: [], distance: 13.04, yaw: -.38, pitch: .56, lights: [],
    orbit: { minPitch: -1.54, minZoom: .32, maxZoom: 2.6, maxPortraitScale: 2.7 },
    sky: { fragment: galaxy, value: () => spread },
    bloom: { threshold: .55, knee: .22, radius: 4, intensity: 1.14 },
    action,
    reset() { launch = 4; },
    camera(t) {
      return { yaw: .038*t + .4*dive, center: [0,-.55*(1-dive),0], pitch: -.524*dive, zoom: 1 - .714*dive,
        roll: .229 * Math.cos(t*.17) - .16*dive };
    },
    control: { label: 'Arm spread', initial: 24, set(value) { spread = value / 100; } },
    update(t) {
      clock = t;
      const phase = Math.max(0, Math.min(1,(t-launch)/14));
      dive = Math.sin(Math.PI * phase) ** 2;
      action.label = phase > 0 && phase < .5 ? 'Pull back' : 'Fly through';
    },
    gpu: {
      count,
      async attach(renderer) {
        const { device } = renderer;
        const mesh = createTerraSphere({ radius: 1, segments: 6, rings: 3 });
        const assets: TerraSceneAssetHandle[] = [];
        for (const [i, color] of colors.entries()) {
          const node = new Node('star');
          assets.push(await renderer.loadSceneAsset('band-' + i, {
            kind: 'programmatic',
            scene: {
              roots: [node], meshes: [mesh], lights: [],
              materials: [createTerraPbrMaterial({ emissiveFactor: color })],
              meshBindings: [{ node, meshIndex: 0, materialIndex: 0 }],
            },
          }));
        }
        // GPU poses drive rigid instances directly, without CPU scene-node placements.
        const handles = renderer.applySceneInstanceChanges({
          creates: Array.from({ length: count }, (_, i) => ({
            id: 'star-' + i, asset: assets[Math.floor(i / perBand)],
          })),
        });
        const pipeline = await device.createComputePipelineAsync({
          layout: 'auto', compute: { module: device.createShaderModule({ code }), entryPoint: 'orbit' },
        });
        const poses = device.createBuffer({ size: count * 16, usage: GPUBufferUsage.STORAGE });
        const params = device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
        const release = () => { params.destroy(); poses.destroy(); };
        try {
          const group = device.createBindGroup({
            layout: pipeline.getBindGroupLayout(0), entries: [
              { binding: 0, resource: { buffer: params } },
              { binding: 1, resource: { buffer: poses } },
            ],
          });
          const binding = await renderer.bindSceneInstanceGpuPoses(handles, { buffer: poses });
          const values = new Float32Array([0, 0, count, 0, 0, 0, 0, 0]);
          return {
            draw(seconds, eye) {
              values[0] = seconds;
              values[1] = spread;
              values[3] = dive;
              values.set(eye, 4);
              device.queue.writeBuffer(params, 0, values);
              const encoder = device.createCommandEncoder();
              const pass = encoder.beginComputePass();
              pass.setPipeline(pipeline);
              pass.setBindGroup(0, group);
              pass.dispatchWorkgroups(Math.ceil(count / 64));
              pass.end();
              device.queue.submit([encoder.finish()]);
            },
            dispose() {
              binding.dispose();
              release();
              // The stage disposes the renderer with all its resident assets and instances.
            },
          };
        } catch (error) {
          release();
          throw error;
        }
      },
    },
  };
}
