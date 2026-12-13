import { camera, frame, renderer, size, type V3 } from '../common.ts';
import type { View } from '../ui.ts';
import { createScenery } from './scenery.ts';
import shader from './cloud-flight.wgsl?raw';


// The shader uses a separate storage binding only for the initialization
// pass. The flight pass sees a read-only, trilinearly filtered texture.
async function cloudVolume(device: GPUDevice, module: GPUShaderModule) {
  const size = 128;
  const bake = await device.createComputePipelineAsync({
    label: 'Cloudlift weather volume', layout: 'auto', compute: { module, entryPoint: 'bakeClouds' },
  });
  const volume = device.createTexture({
    label: 'Cloudlift density inputs', dimension: '3d', size: [size,size,size], format: 'rgba8unorm',
    usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
  });
  try {
    const resource = volume.createView();
    const sampler = device.createSampler({
      minFilter: 'linear', magFilter: 'linear', addressModeU: 'repeat', addressModeV: 'repeat', addressModeW: 'repeat',
    });
    const output = device.createBindGroup({ layout: bake.getBindGroupLayout(0), entries: [{ binding:3, resource }] });
    const encoder = device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    pass.setPipeline(bake); pass.setBindGroup(0, output);
    pass.dispatchWorkgroups(size/4,size/4,size/4); pass.end();
    device.queue.submit([encoder.finish()]);
    return {
      entries: [{ binding:1, resource }, { binding:2, resource:sampler }],
      bytes: size**3*4, destroy: () => volume.destroy(),
    };
  } catch (error) {
    volume.destroy();
    throw error;
  }
}

const schedules = [
  { sky: [0.085, 0.30, 0.68], fog: [0.65, 0.92, 1.52], sun: [1.78, 1.63, 1.47], direction: [-0.43, 0.43, 0.79] },
  { sky: [0.18, 0.26, 0.62], fog: [0.96, 0.40, 0.24], sun: [2.25, 0.91, 0.42], direction: [-0.59, 0.083, 0.80] },
  { sky: [0.014, 0.035, 0.092], fog: [0.21, 0.33, 0.65], sun: [0.56, 0.72, 1.15], direction: [0.41, 0.45, 0.79] },
  { sky: [0.046, 0.135, 0.35], fog: [.97, .35, .065], sun: [2.8, 1.19, .45], direction: [-0.32, 0.098, 0.945] },
] as const;

const initialHeight = 137;
const gateDistance = 230;
const gateX = (index: number) => 18+Math.sin(index*1.27)*45;
const gateY = (index: number) => 109+Math.cos(index*.92)*18;

export async function mountCloudFlight(view: View) {
  const { canvas } = view;
  const render = await renderer(canvas, { hdrBloom: { threshold: .93, knee: .28, intensity: .22, radius: 3 } });
  const gpu = await createScenery(render.device, 'Cloudlift volumetric flight', shader, cloudVolume).catch(async error => {
    await render.dispose();
    throw error;
  });
  const lighting = view.choice('Sky', ['Day', 'Dusk', 'Night', 'Dawn']);
  lighting.selectedIndex = 3;
  const reduced = matchMedia('(prefers-reduced-motion: reduce)').matches;
  const autopilot = view.button('Autopilot', button => {
    guided = !guided;
    button.setAttribute('aria-pressed', String(guided));
  });
  const pause = view.button(reduced ? 'Resume' : 'Pause', button => {
    paused = !paused;
    button.textContent = paused ? 'Resume' : 'Pause';
  });
  view.button('Restart', () => {
    x = z = steer = climb = bank = time = passed = gate = 0;
    y = initialHeight;
    cursor = undefined;
    held.clear();
    guided = true;
    autopilot.setAttribute('aria-pressed','true');
  });
  const readout = view.output();
  const lifetime = new AbortController();
  const signal = lifetime.signal;
  const held = new Set<string>();
  let guided = true, paused = reduced;
  let x = 0, y = initialHeight, z = 0, steer = 0, climb = 0, bank = 0, time = 0;
  let gate = 0, passed = 0;
  let cursor: readonly [number, number] | undefined;
  autopilot.setAttribute('aria-pressed', 'true');
  canvas.addEventListener('pointermove', event => {
    if (event.pointerType === 'touch' && !event.buttons) return;
    const bounds = canvas.getBoundingClientRect();
    cursor = [(event.clientX-bounds.left)/bounds.width*2-1, (event.clientY-bounds.top)/bounds.height*2-1];
  }, { signal });
  canvas.addEventListener('pointerdown', event => {
    guided = false;
    autopilot.setAttribute('aria-pressed', 'false');
    canvas.focus();
    if (event.pointerType === 'touch') {
      canvas.setPointerCapture(event.pointerId);
      const rect = canvas.getBoundingClientRect();
      cursor = [(event.clientX-rect.left)/rect.width*2-1,(event.clientY-rect.top)/rect.height*2-1];
    }
  }, { signal });
  for (const event of ['pointerleave', 'pointerup', 'pointercancel']) {
    canvas.addEventListener(event, () => { cursor = undefined; }, { signal });
  }
  const keys = ['KeyW','KeyA','KeyS','KeyD','ArrowUp','ArrowLeft','ArrowDown','ArrowRight'];
  canvas.addEventListener('keydown', event => {
    if (keys.includes(event.code)) {
      event.preventDefault();
      held.add(event.code);
      guided = false;
      autopilot.setAttribute('aria-pressed', 'false');
    }
    if (event.code === 'Space' && !event.repeat) {
      event.preventDefault();
      pause.click();
      canvas.focus();
    }
  }, { signal });
  window.addEventListener('keyup', event => held.delete(event.code), { signal });
  canvas.addEventListener('blur', () => held.clear(), { signal });
  canvas.style.touchAction = 'none';
  view.hint('Follow the sunrise through the cloud banks. Click or touch to fly, then steer with the pointer or WASD. Space pauses the flight.',
    { text: 'Inspired by Cloud Flight · Karim Beyrouti', href: 'https://karimbeyrouti.github.io/rainforest/codevember.html#/flight' });

  view.run(async (_elapsed, dt) => {
    const resized = size(canvas, render, .9);
    if (resized) await resized;
    const keyX = Number(held.has('KeyD') || held.has('ArrowRight'))-Number(held.has('KeyA') || held.has('ArrowLeft'));
    const keyY = Number(held.has('KeyW') || held.has('ArrowUp'))-Number(held.has('KeyS') || held.has('ArrowDown'));
    const flightSpeed = 35;
    if (!paused) {
      const blend = 1-Math.exp(-2.8*dt);
      const targetX = guided ? Math.max(-1, Math.min(1, (x-gateX(gate))*.045)) : keyX || cursor?.[0] || 0;
      const targetY = guided ? Math.max(-1, Math.min(1, (gateY(gate)-y)*.075)) : keyY || -(cursor?.[1] ?? 0);
      steer += (targetX-steer)*blend;
      climb += (targetY-climb)*blend;
      bank += (steer*(reduced ? .18 : .61)-bank)*blend;
      x -= steer*25*dt;
      y = Math.max(36, Math.min(215, y+climb*17*dt));
      z += flightSpeed*dt;
      time += dt;
      if (z >= (gate+1)*gateDistance) {
        if (Math.hypot(x-gateX(gate), y-gateY(gate)) < 23) passed++;
        gate++;
      }
    }
    const environment = schedules[lighting.selectedIndex] ?? schedules[0]!;
    const eye: V3 = [x, y+5.0, z-10.5];
    const look: V3 = [-steer*.13, -.25+climb*.072, 1];
    gpu.data.set([...environment.direction, bank],16);
    gpu.data.set([...environment.sky,gate],20);
    gpu.data.set([...environment.fog,lighting.selectedIndex],24);
    gpu.data.set([...environment.sun,climb],28);
    gpu.submit(eye,look,canvas,time,1.02);
    const target: V3 = [eye[0]+look[0],eye[1]+look[1],eye[2]+look[2]];
    render.render(frame(camera(eye,target,canvas.width/canvas.height,1.02)), { terrain: gpu.draw });
    readout.value = `${Math.round(y+610)} m altitude · 126 km/h · ${passed}/${gate} markers`;
  }, () => {
    lifetime.abort();
    void gpu.draw.dispose().finally(() => render.dispose());
  });
}
