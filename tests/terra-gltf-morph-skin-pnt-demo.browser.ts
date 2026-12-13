import { prepareGltfGpuMorphSkinPntGlb } from '../src/terra/gltf/animation/gltf-morph-skin-pnt-gltf-adapter.ts';
import {
  createGltfGpuMorphSkinPntInstance,
  type GltfGpuMorphSkinPntInstance,
} from '../src/terra/gltf/animation/gltf-morph-skin-pnt.ts';
import {
  createGltfMorphSkinPntSceneController,
  type GltfMorphSkinPntSceneController,
} from '../src/terra/gltf/animation/gltf-morph-skin-pnt-animation.ts';
import { buildMorphSkinPntAnimatedGlb } from './support/terra/fixtures/gltf-morph-skin-pnt-animation-fixture.ts';

const canvas = document.querySelector<HTMLCanvasElement>('#demo');
const status = document.querySelector<HTMLElement>('#status');
const playButton = document.querySelector<HTMLButtonElement>('#play');
const resetButton = document.querySelector<HTMLButtonElement>('#reset');
const clipSelect = document.querySelector<HTMLSelectElement>('#clip');
if (!canvas || !status || !playButton || !resetButton || !clipSelect) {
  throw new Error('Morph-skin demo is missing required controls');
}

let pageHidden = false;
let stopped = false;
let ready = false;
let playing = false;
let disposed = false;
let elapsed = 0;
let playbackOrigin = 0;
let rafId = 0;
let context: GPUCanvasContext | undefined;
let device: GPUDevice | undefined;
let instance: GltfGpuMorphSkinPntInstance | undefined;
let controller: GltfMorphSkinPntSceneController | undefined;
let indexBuffer: GPUBuffer | undefined;
let pipeline: GPURenderPipeline | undefined;
let selectedIndexBufferFormat: GPUIndexFormat = 'uint16';
let lastPoseLabel = '';
let lastStatusUpdate = 0;
let uncapturedErrorListener: ((event: GPUUncapturedErrorEvent) => void) | undefined;

function show(message: string): void {
  status!.textContent = message;
}
function assertSetupLive(): void {
  if (pageHidden || stopped || disposed) throw new Error('Demo setup was interrupted by pagehide or device loss.');
}
function stopPlayback(): void {
  playing = false;
  playButton!.textContent = 'Play';
  if (rafId) cancelAnimationFrame(rafId);
  rafId = 0;
}
function cleanup(): void {
  if (disposed) return;
  disposed = true;
  stopped = true;
  ready = false;
  stopPlayback();
  if (uncapturedErrorListener && device) device.removeEventListener('uncapturederror', uncapturedErrorListener);
  uncapturedErrorListener = undefined;
  try { controller?.dispose(); } catch { /* continue releasing owned resources */ }
  controller = undefined;
  try { instance?.dispose(); } catch { /* continue releasing owned resources */ }
  instance = undefined;
  try { indexBuffer?.destroy(); } catch { /* continue releasing owned resources */ }
  indexBuffer = undefined;
  pipeline = undefined;
  try { context?.unconfigure(); } catch { /* continue releasing owned resources */ }
  context = undefined;
  try { device?.destroy(); } catch { /* device may already be lost */ }
  device = undefined;
}

window.addEventListener('pagehide', () => {
  pageHidden = true;
  if (ready) cleanup();
}, { once: true });

function resizeCanvas(): void {
  const pixelRatio = Math.min(2, Math.max(1, window.devicePixelRatio || 1));
  const width = Math.max(1, Math.floor(canvas!.clientWidth * pixelRatio));
  const height = Math.max(1, Math.floor(canvas!.clientHeight * pixelRatio));
  if (canvas!.width !== width || canvas!.height !== height) {
    canvas!.width = width;
    canvas!.height = height;
  }
}

function drawFrame(timeSeconds: number): void {
  if (!ready || disposed || !controller || !instance || !context || !device || !pipeline || !indexBuffer) return;
  try {
    const pose = controller.sample(timeSeconds);
    resizeCanvas();
    const view = context.getCurrentTexture().createView();
    const descriptor: GPURenderPassDescriptor = {
      colorAttachments: [{
        view,
        loadOp: 'clear',
        storeOp: 'store',
        clearValue: { r: 0.035, g: 0.055, b: 0.09, a: 1 },
      }],
    };
    instance.submitFrame(pose.weights, pose.jointMatrices, descriptor, (setup, buffers) => {
      setup.setPipeline(pipeline!);
      setup.setVertexBuffer(0, buffers.positions);
      setup.setVertexBuffer(1, buffers.normals);
      setup.setVertexBuffer(2, buffers.tangents);
      setup.setIndexBuffer(indexBuffer!, selectedIndexBufferFormat);
      setup.setViewport(0, 0, canvas!.width, canvas!.height, 0, 1);
      setup.setScissorRect(0, 0, canvas!.width, canvas!.height);
    });
    lastPoseLabel = 'clip ' + pose.animationIndex + ' · t=' + pose.timeSeconds.toFixed(3) +
      ' s · weights [' + Array.from(pose.weights).map((value) => value.toFixed(2)).join(', ') + ']';
    const now = performance.now();
    if (!playing || now - lastStatusUpdate > 120) {
      lastStatusUpdate = now;
      show((playing ? 'PLAYING · ' : 'READY · ') + lastPoseLabel + '\nGPU buffers: ' +
        instance.fixedGpuBufferBytes.toLocaleString() + ' bytes. Runtime uses no CPU readback.');
    }
  } catch (error) {
    stopPlayback();
    const message = error instanceof Error ? error.message : String(error);
    show('POSE REJECTED · ' + message + '\nThe draw path stops on invalid pose; choose a supported clip or Reset.');
  }
}

function animate(now: number): void {
  rafId = 0;
  if (!playing || disposed || !ready) return;
  elapsed = ((now - playbackOrigin) / 1000) % 1;
  drawFrame(elapsed);
  if (playing && !disposed) rafId = requestAnimationFrame(animate);
}
function requestSingleFrame(): void {
  if (rafId) cancelAnimationFrame(rafId);
  rafId = requestAnimationFrame((now) => {
    rafId = 0;
    drawFrame(elapsed || now * 0);
  });
}

playButton.addEventListener('click', () => {
  if (!ready || disposed) return;
  if (playing) {
    stopPlayback();
    drawFrame(elapsed);
  } else {
    playing = true;
    playButton!.textContent = 'Pause';
    playbackOrigin = performance.now() - elapsed * 1000;
    rafId = requestAnimationFrame(animate);
  }
});
resetButton.addEventListener('click', () => {
  if (!ready || disposed || !controller) return;
  stopPlayback();
  try {
    const pose = controller.reset();
    elapsed = pose.timeSeconds;
    drawFrame(elapsed);
  } catch (error) {
    show('RESET FAILED · ' + (error instanceof Error ? error.message : String(error)));
  }
});
clipSelect.addEventListener('change', () => {
  if (!ready || disposed || !controller) return;
  const wasPlaying = playing;
  stopPlayback();
  try {
    const clipIndex = Number(clipSelect!.value);
    const pose = controller.selectClip(clipIndex);
    elapsed = pose.timeSeconds;
    drawFrame(elapsed);
    if (wasPlaying) {
      playing = true;
      playButton!.textContent = 'Pause';
      playbackOrigin = performance.now() - elapsed * 1000;
      rafId = requestAnimationFrame(animate);
    }
  } catch (error) {
    stopPlayback();
    show('CLIP REJECTED · ' + (error instanceof Error ? error.message : String(error)));
  }
});

async function initialize(): Promise<void> {
  if (!navigator.gpu) {
    show('UNAVAILABLE · This browser does not expose WebGPU.');
    return;
  }
  const adapter = await navigator.gpu.requestAdapter();
  assertSetupLive();
  if (!adapter) {
    show('UNAVAILABLE · navigator.gpu.requestAdapter() returned no adapter.');
    return;
  }
  device = await adapter.requestDevice();
  assertSetupLive();
  const activeDevice = device;
  void activeDevice.lost.then((info) => {
    if (disposed) return;
    stopped = true;
    if (ready) {
      show('DEVICE LOST · ' + info.message);
      cleanup();
    }
  });
  uncapturedErrorListener = (event) => {
    event.preventDefault();
    stopped = true;
    show('GPU ERROR · ' + event.error.message);
    if (ready) cleanup();
  };
  device.addEventListener('uncapturederror', uncapturedErrorListener);
  context = canvas!.getContext('webgpu') ?? undefined;
  if (!context) throw new Error('Canvas does not provide a WebGPU context.');
  const canvasFormat = navigator.gpu.getPreferredCanvasFormat();
  context.configure({ device, format: canvasFormat, alphaMode: 'opaque' });
  resizeCanvas();
  assertSetupLive();

  const glb = buildMorphSkinPntAnimatedGlb();
  const prepared = prepareGltfGpuMorphSkinPntGlb(glb, { meshIndex: 0, primitiveIndex: 0, nodeIndex: 0 });
  controller = createGltfMorphSkinPntSceneController(glb, prepared);
  assertSetupLive();
  instance = await createGltfGpuMorphSkinPntInstance(device, prepared);
  if (stopped || pageHidden || disposed) {
    instance.dispose();
    instance = undefined;
    assertSetupLive();
  }
  selectedIndexBufferFormat = prepared.morph.indexFormat;
  const indexBytes = prepared.morph.indices.byteLength;
  indexBuffer = device.createBuffer({
    label: 'morph-skin animation demo GLB indices',
    size: Math.max(4, Math.ceil(indexBytes / 4) * 4),
    usage: GPUBufferUsage.INDEX,
    mappedAtCreation: true,
  });
  new Uint8Array(indexBuffer.getMappedRange()).set(
    new Uint8Array(prepared.morph.indices.buffer, prepared.morph.indices.byteOffset, indexBytes),
  );
  indexBuffer.unmap();

  const shader = device.createShaderModule({ label: 'morph-skin animation demo shader', code: `
    struct VertexOut {
      @builtin(position) position: vec4<f32>,
      @location(0) normal: vec3<f32>,
      @location(1) tint: vec3<f32>,
    };
    @vertex fn vs(
      @location(0) position: vec4<f32>,
      @location(1) normal: vec4<f32>,
      @location(2) tangent: vec4<f32>,
    ) -> VertexOut {
      var out: VertexOut;
      out.position = vec4<f32>(position.xyz, 1.0);
      out.normal = normalize(normal.xyz);
      out.tint = vec3<f32>(0.26 + abs(tangent.w) * 0.10, 0.58, 0.92);
      return out;
    }
    @fragment fn fs(input: VertexOut) -> @location(0) vec4<f32> {
      let light = 0.28 + 0.72 * max(dot(normalize(input.normal), normalize(vec3<f32>(0.25, 0.35, 1.0))), 0.0);
      return vec4<f32>(input.tint * light, 1.0);
    }
  ` });
  const compilation = await shader.getCompilationInfo();
  const shaderErrors = compilation.messages.filter((message) => message.type === 'error');
  if (shaderErrors.length) throw new Error('WGSL compile failed: ' + shaderErrors.map((item) => item.message).join('; '));
  assertSetupLive();
  pipeline = device.createRenderPipeline({
    label: 'morph-skin animation demo pipeline',
    layout: 'auto',
    vertex: {
      module: shader,
      entryPoint: 'vs',
      buffers: [
        { arrayStride: 16, attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x4' }] },
        { arrayStride: 16, attributes: [{ shaderLocation: 1, offset: 0, format: 'float32x4' }] },
        { arrayStride: 16, attributes: [{ shaderLocation: 2, offset: 0, format: 'float32x4' }] },
      ],
    },
    fragment: { module: shader, entryPoint: 'fs', targets: [{ format: canvasFormat }] },
    primitive: { topology: 'triangle-list', cullMode: 'none', frontFace: 'ccw' },
  });
  assertSetupLive();

  if (prepared.morph.indices.length !== 3) throw new Error('Generated GLB has unexpected indexed draw size.');
  controller.selectClip(0);
  ready = true;
  clipSelect!.innerHTML = '';
  clipSelect!.append(new Option('Morph + joint turn', '0'));
  clipSelect!.append(new Option('Alternate pose', '1'));
  clipSelect!.append(new Option('Singular pose (expected reject)', '2'));
  clipSelect!.value = '0';
  playButton!.disabled = false;
  resetButton!.disabled = false;
  clipSelect!.disabled = false;
  show('READY · Generated GLB: 3 vertices, 2 morph targets, one animated skin. ' +
    'Clip 2 contains a singular scale and is intentionally rejected by pose validation. ' +
    'GPU buffers: ' + instance.fixedGpuBufferBytes.toLocaleString() + ' bytes. Runtime has no CPU readback.');
  requestSingleFrame();
}

void initialize().catch((error) => {
  const message = error instanceof Error ? error.message : String(error);
  if (!pageHidden) show('SETUP FAILED · ' + message + '\nLimits: GLB ≤64 MiB, ≤4096 nodes, ≤64 clips, ≤256 channels/clip, ≤64 MiB sampler decode, ≤128 MiB pose-validator workspace, and the PNT instance GPU buffer cap.');
  cleanup();
});
