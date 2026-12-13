import { mat4, vec3, createTerraTextureBloomQuality, type TerraTextureBloomQualityResources } from '../engine-lab.ts';
import { createTerraBox, TerraDevice } from '@realityfork/terra/render';
import { createApp } from '@realityfork/terra/runtime';
import { CameraParallax, measureFrame } from './reference/cameraRig.js';
import { CONFIG } from './reference/config.js';
import { OrbSim, type Point } from './reference/orbSim.js';
import { SwarmSim, type ParticleFamily } from './reference/swarmSim.js';
import { bindScenePointer, createScenePlayback, profiles, setSceneFrame, stepScene } from './reference/scenePlayback.js';
import { createTerraDustSimulation } from './reference/dustSimulation.js';
import { createMusicStage } from './music-stage.ts';
import { connectMusicClock, reportMusicReady } from './music-channel.ts';
import shaderCode from './terra.wgsl?raw';

const canvas = document.querySelector<HTMLCanvasElement>('canvas')!;
const errorLabel = document.querySelector<HTMLParagraphElement>('#error')!;
const params = new URLSearchParams(location.search);
const quality = params.get('q');
const { dust: dustCount, cubes: cubeCount } = profiles[quality === 'low' || quality === 'medium' ? quality : 'high'];
const playback = createScenePlayback(params);
const hdrFormat = 'rgba16float';
const depthFormat = 'depth32float';
const particleStride = 12;
const dustExposure = Math.pow(45000 / dustCount, 0.70);
const fov = CONFIG.camera.fov * Math.PI / 180;
const snapshot = () => measureFrame(CONFIG, {
  width: canvas.clientWidth, height: canvas.clientHeight, devicePixelRatio: 1, maxDpr: 1, maxPixels: Infinity,
});
const vector = (point: Point) => vec3.fromValues(point.x, point.y, point.z);

function report(message: Record<string, unknown>) {
  if (window.parent !== window) window.parent.postMessage({ bench: 'terra', ...message }, location.origin);
}

function displayError(error: unknown) {
  const message = error instanceof Error ? error.message : String(error);
  errorLabel.textContent = message;
  errorLabel.hidden = false;
  report({ error: message });
}

function writeParticles(out: Float32Array, family: ParticleFamily, count: number) {
  const rot = family.rot;
  for (let i = 0; i < count; i++) {
    const s = i * 4;
    const d = i * particleStride;
    out[d] = family.pos[s]!; out[d + 1] = family.pos[s + 1]!;
    out[d + 2] = family.pos[s + 2]!; out[d + 3] = family.pos[s + 3]!;
    out[d + 4] = rot[s]!; out[d + 5] = rot[s + 1]!; out[d + 6] = rot[s + 2]!; out[d + 7] = rot[s + 3]!;
    out[d + 8] = family.data[s]!; out[d + 10] = family.data[s + 2]!;
  }
}

interface Targets {
  width: number;
  height: number;
  hdrView: GPUTextureView;
  depthView: GPUTextureView;
  post: GPUBindGroup;
  bloom: TerraTextureBloomQualityResources;
  release(): void;
}

async function main() {
  const app = createApp({ maxFrameDt: 1 / 30, onError: displayError });
  // The comparison removes the current iframe before creating another renderer.
  window.addEventListener('pagehide', () => app.dispose(), { once: true });
  try {
    const gpu = await TerraDevice.create(canvas, { adapterOptions: { powerPreference: 'high-performance' } });
    if (app.root.closed) { gpu.destroy(); return; }
    app.root.own(gpu, value => value.destroy());
    const { device } = gpu;
    device.addEventListener('uncapturederror', event => { app.stop(); displayError(event.error); });
    void device.lost.then(loss => {
      if (loss.reason !== 'destroyed' && !app.root.closed) { app.stop(); displayError(loss.message || 'Устройство WebGPU отключилось'); }
    });
    const buffer = (label: string, size: number, usage: GPUBufferUsageFlags) =>
      app.root.own(device.createBuffer({ label, size, usage }), value => value.destroy());
    const shader = device.createShaderModule({ label: 'The Light · Terra scene', code: shaderCode });
    const diagnostics = await shader.getCompilationInfo();
    const issues = diagnostics.messages.filter(message => message.type === 'error');
    if (issues.length) throw new Error(issues.map(issue => issue.lineNum + ' ' + issue.message).join('\n'));
    const frameBuffer = buffer('VFX frame', 240, GPUBufferUsage.COPY_DST | GPUBufferUsage.UNIFORM);
    const layout = (entries: GPUBindGroupLayoutEntry[]) => device.createBindGroupLayout({ entries });
    const frameLayout = layout([{ binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT,
      buffer: { type: 'uniform' } }]);
    const renderParticles = layout([{ binding: 0, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } }]);
    const postLayout = layout([
      { binding: 3, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
      { binding: 4, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
      { binding: 5, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'depth' } },
      { binding: 6, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
    ]);
    const frameGroup = device.createBindGroup({ layout: frameLayout, entries: [{ binding: 0, resource: { buffer: frameBuffer } }] });
    const pipelineLayout = (...rest: GPUBindGroupLayout[]) => device.createPipelineLayout({ bindGroupLayouts: [frameLayout, ...rest] });
    const additive: GPUBlendState = {
      color: { srcFactor: 'one', dstFactor: 'one', operation: 'add' },
      alpha: { srcFactor: 'zero', dstFactor: 'one', operation: 'add' },
    };
    const standardDepth = { format: depthFormat, depthWriteEnabled: true, depthCompare: 'less-equal' } as const;
    const [backdrop, cube, flake, post] = await Promise.all([
      device.createRenderPipelineAsync({
        layout: pipelineLayout(), vertex: { module: shader, entryPoint: 'full' },
        fragment: { module: shader, entryPoint: 'backdrop', targets: [{ format: hdrFormat }] }, depthStencil: standardDepth,
      }),
      device.createRenderPipelineAsync({
        layout: pipelineLayout(renderParticles), vertex: { module: shader, entryPoint: 'cube', buffers: [{
          arrayStride: 24, attributes: [
            { shaderLocation: 0, offset: 0, format: 'float32x3' },
            { shaderLocation: 1, offset: 12, format: 'float32x3' },
          ],
        }] },
        fragment: { module: shader, entryPoint: 'cubeColor', targets: [{ format: hdrFormat }] },
        primitive: { cullMode: 'back' }, depthStencil: standardDepth,
      }),
      device.createRenderPipelineAsync({
        layout: pipelineLayout(renderParticles), vertex: { module: shader, entryPoint: 'flake' },
        fragment: { module: shader, entryPoint: 'flakeColor', targets: [{ format: hdrFormat, blend: additive }] },
        depthStencil: { ...standardDepth, depthWriteEnabled: false },
      }),
      device.createRenderPipelineAsync({
        layout: pipelineLayout(postLayout), vertex: { module: shader, entryPoint: 'full' },
        fragment: { module: shader, entryPoint: 'finish', targets: [{ format: gpu.format }] },
      }),
    ]);
    if (app.root.closed) return;
    const box = createTerraBox();
    const vertices = new Float32Array(box.positions.length * 2);
    for (let i = 0; i < box.positions.length; i += 3) {
      vertices.set(box.positions.subarray(i, i + 3), i * 2);
      vertices.set(box.normals.subarray(i, i + 3), i * 2 + 3);
    }
    const mesh = buffer('VFX cube vertices', vertices.byteLength, GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST);
    const indices = buffer('VFX cube indices', box.indices.byteLength, GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST);
    device.queue.writeBuffer(mesh, 0, vertices);
    device.queue.writeBuffer(indices, 0, new Uint32Array(box.indices));
    const cubes = buffer('VFX cube instances', cubeCount * particleStride * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
    let frame = snapshot();
    const orb = new OrbSim(CONFIG);
    const camera = new CameraParallax(CONFIG);
    const swarm = new SwarmSim({ config: CONFIG, frame, dustCount, cubeCount, simulateDust: false });
    const dustSimulation = await createTerraDustSimulation(swarm, CONFIG, device);
    if (app.root.closed) { dustSimulation.dispose(); return; }
    app.root.own(dustSimulation, sim => sim.dispose());
    const groups = [cubes, dustSimulation.buffer].map(source => device.createBindGroup({
      layout: renderParticles, entries: [{ binding: 0, resource: { buffer: source } }],
    }));
    const cubeRows = new Float32Array(cubeCount * particleStride);
    const sampler = device.createSampler({ magFilter: 'linear', minFilter: 'linear' });
    let targets: Targets | undefined;
    let resizing = false;
    app.root.own(() => targets?.release(), release => release());
    async function resize() {
      if (resizing || app.root.closed) return;
      const measured = snapshot();
      const width = Math.max(1, Math.min(device.limits.maxTextureDimension2D, Math.round(measured.width * measured.dpr)));
      const height = Math.max(1, Math.min(device.limits.maxTextureDimension2D, Math.round(measured.height * measured.dpr)));
      if (targets?.width === width && targets.height === height) return;
      resizing = true;
      const textureUsage = GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING;
      const hdr = device.createTexture({ size: [width, height], format: hdrFormat, usage: textureUsage });
      const depth = device.createTexture({ size: [width, height], format: depthFormat, usage: textureUsage });
      let bloom: TerraTextureBloomQualityResources | undefined;
      let committed = false;
      try {
        bloom = await createTerraTextureBloomQuality(device, width, height, hdr,
          { threshold: CONFIG.post.bloomThreshold, knee: 0.5, intensity: CONFIG.post.bloomStrength }, 'medium');
        if (app.root.closed) return;
        const hdrView = hdr.createView(), depthView = depth.createView();
        const post = device.createBindGroup({ layout: postLayout, entries: [
          { binding: 3, resource: hdrView }, { binding: 4, resource: bloom.outputView },
          { binding: 5, resource: depthView }, { binding: 6, resource: sampler },
        ] });
        const previous = targets;
        targets = { width, height, hdrView, depthView, post, bloom, release() { bloom!.dispose(); hdr.destroy(); depth.destroy(); } };
        committed = true;
        gpu.resize(width, height);
        frame = measured;
        setSceneFrame(frame, orb, swarm);
        if (previous) void device.queue.onSubmittedWorkDone().then(previous.release, previous.release);
      } finally {
        if (!committed) { bloom?.dispose(); hdr.destroy(); depth.destroy(); }
        resizing = false;
      }
    }
    await resize();
    if (app.root.closed) return;
    const observer = new ResizeObserver(() => {
      void resize().catch(error => { app.stop(); displayError(error); });
    });
    observer.observe(canvas);
    app.root.own(observer, value => value.disconnect());

    const view = mat4.create(), projection = mat4.create(), clip = mat4.create();
    const uniform = new Float32Array(60);
    const spot = CONFIG.light.spot;
    const axis = spot.target.map((v, i) => v - spot.position[i]!);
    const axisLength = Math.hypot(...axis);
    const clock = connectMusicClock(params);
    const music = clock && createMusicStage(clock, orb, swarm, dustSimulation);
    if (!music) app.root.own(bindScenePointer(canvas, orb, playback), cleanup => cleanup());
    if (!music && playback.fixed) {
      Object.defineProperty(window, '__bench', { value: { playback, swarm, orb, parallax: camera, dustSimulation } });
    }

    let sampleStart = performance.now();
    let sampleCount = 0;
    app.use({ id: 'The Light', install({ system }) {
      system({ id: 'scene', phase: 'render', run({ frameDt: dt }) {
        const target = targets!;
        const now = performance.now();
        const musicFrame = music?.advance(frame);
        if (!musicFrame) playback.advance(dt, (step, time) => stepScene(step, time, frame, orb, camera, swarm, dustSimulation.step));
        const simulationMs = performance.now() - now;
        if (!musicFrame && !playback.ready) return undefined;
        const pose = musicFrame?.pose;
        const time = musicFrame?.time ?? playback.time;
        const eye = pose ? vec3.fromValues(...pose.eye) : vector(camera.cameraOffset);
        const aim = pose ? vec3.fromValues(...pose.aim) : vector(camera.lookAt);
        const fieldOfView = pose ? pose.fov * Math.PI / 180 : fov;
        const tangent = Math.tan(fieldOfView * 0.5);
        mat4.lookAt(view, eye, aim, [0, 1, 0]);
        mat4.perspectiveZO(projection, fieldOfView, frame.aspect, 0.5, 140);
        mat4.multiply(clip, projection, view);
        const { x, y, z } = orb.position;
        uniform.set(clip);
        uniform.set([eye[0]!, eye[1]!, eye[2]!, 0], 16);
        uniform.set([view[0]! * tangent * frame.aspect, view[4]! * tangent * frame.aspect, view[8]! * tangent * frame.aspect, 0], 20);
        uniform.set([view[1]! * tangent, view[5]! * tangent, view[9]! * tangent, 0], 24);
        uniform.set([-view[2]!, -view[6]!, -view[10]!, 0], 28);
        uniform.set([x, y, z, orb.intensityFactor], 32);
        uniform.set([0.5, 140, 0, 0], 36);
        const focus = -(view[2]! * x + view[6]! * y + view[10]! * z + view[14]!);
        uniform.set([target.width, target.height, focus, target.height * 0.5 / tangent], 40);
        uniform.set([time, 0, swarm.reveal, dustExposure], 44);
        uniform.set([...spot.position, spot.intensity * (pose?.spotGain ?? 1)], 48);
        uniform.set([...axis.map(value => value / axisLength), Math.cos(spot.angle)], 52);
        uniform.set([CONFIG.world.floorY, CONFIG.world.wallZ, CONFIG.world.coveRadius, CONFIG.orb.radius], 56);
        device.queue.writeBuffer(frameBuffer, 0, uniform);
        writeParticles(cubeRows, swarm.cubes, swarm.activeCubes);
        device.queue.writeBuffer(cubes, 0, cubeRows, 0, swarm.activeCubes * particleStride);

        const drawStart = performance.now();
        const encoder = device.createCommandEncoder({ label: 'The Light · Terra frame' });
        const scene = encoder.beginRenderPass({
          colorAttachments: [{ view: target.hdrView, loadOp: 'clear', storeOp: 'store', clearValue: [0, 0, 0, 1] }],
          depthStencilAttachment: { view: target.depthView, depthClearValue: 1, depthLoadOp: 'clear', depthStoreOp: 'store' },
        });
        scene.setPipeline(backdrop);
        scene.setBindGroup(0, frameGroup);
        scene.draw(3);
        scene.setPipeline(cube);
        scene.setBindGroup(1, groups[0]!);
        scene.setVertexBuffer(0, mesh);
        scene.setIndexBuffer(indices, 'uint32');
        scene.drawIndexed(box.indices.length, swarm.activeCubes);
        scene.setPipeline(flake);
        scene.setBindGroup(1, groups[1]!);
        scene.draw(6, swarm.activeDust);
        scene.end();
        target.bloom.encode(encoder);
        const screen = encoder.beginRenderPass({
          colorAttachments: [{ view: gpu.currentTexture().createView(), loadOp: 'clear', storeOp: 'store', clearValue: [0, 0, 0, 1] }],
        });
        screen.setPipeline(post);
        screen.setBindGroup(0, frameGroup);
        screen.setBindGroup(1, target.post);
        screen.draw(3);
        screen.end();
        device.queue.submit([encoder.finish()]);
        sampleCount++;
        if (now - sampleStart >= 550) {
          const frameMs = (now - sampleStart) / sampleCount;
          report({ stats: { fps: 1000 / frameMs, frameMs, dust: swarm.activeDust, cubes: swarm.activeCubes, frame: playback.frame,
            simulationMs, preparationMs: drawStart - now - simulationMs, submitMs: performance.now() - drawStart } });
          sampleStart = now;
          sampleCount = 0;
        }
        if (musicFrame) {
          canvas.dataset.musicTime = musicFrame.time.toFixed(3);
          canvas.dataset.simulationTime = musicFrame.simulationTime.toFixed(3);
        }
        if (!canvas.dataset.ready && music) reportMusicReady();
        canvas.dataset.ready = 'true';
        return undefined;
      } });
      return undefined;
    } });
    app.start();
  } catch (error) {
    app.dispose();
    displayError(error);
  }
}

void main();
