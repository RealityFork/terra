import { parseStaticSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';
import { createViewerPatchGiEmissiveSampleGlb } from './support/terra/viewer/viewer-patch-gi-emissive-sample.ts';
import { prepareViewerPatchGiScene } from '../src/terra/viewer/viewer-patch-gi-scene-adapter.ts';
import { createTerraPatchGiGlbSceneController } from '../src/terra/gi/patch/patch-gi-glb-controller.ts';
import { packTerraPatchGiGlbVisualVertices } from '../src/terra/gi/patch/patch-gi-glb-visual.ts';
import {
  createTerraPatchGiGlbRenderScheduler,
  createTerraPatchGiGlbResourceController,
} from '../src/terra/gi/patch/patch-gi-glb-render-lifecycle.ts';

const canvas = document.querySelector<HTMLCanvasElement>('#canvas');
const status = document.querySelector<HTMLElement>('#status');
const lightX = document.querySelector<HTMLInputElement>('#light-x');
const lightY = document.querySelector<HTMLInputElement>('#light-y');
const lightZ = document.querySelector<HTMLInputElement>('#light-z');
const intensity = document.querySelector<HTMLInputElement>('#intensity');
const blockerX = document.querySelector<HTMLInputElement>('#blocker-x');
const blockerZ = document.querySelector<HTMLInputElement>('#blocker-z');
const indirectOnly = document.querySelector<HTMLInputElement>('#indirect-only');
const labels = {
  x: document.querySelector<HTMLOutputElement>('#light-x-value'),
  y: document.querySelector<HTMLOutputElement>('#light-y-value'),
  z: document.querySelector<HTMLOutputElement>('#light-z-value'),
  intensity: document.querySelector<HTMLOutputElement>('#intensity-value'),
  blockerX: document.querySelector<HTMLOutputElement>('#blocker-x-value'),
  blockerZ: document.querySelector<HTMLOutputElement>('#blocker-z-value'),
};
if (!canvas || !status || !lightX || !lightY || !lightZ || !intensity ||
    !blockerX || !blockerZ || !indirectOnly || Object.values(labels).some(value => !value)) {
  throw new Error('GI controller demo is missing a required page control');
}

const shader = `
struct View {
  rightScale: vec4<f32>,
  upScale: vec4<f32>,
  forwardDepth: vec4<f32>,
  focus: vec4<f32>,
}
@group(0) @binding(0) var<uniform> view: View;
struct VertexIn {
  @location(0) worldPosition: vec3<f32>,
  @location(1) linearContribution: vec3<f32>,
}
struct VertexOut {
  @builtin(position) position: vec4<f32>,
  @location(0) linearContribution: vec3<f32>,
}
@vertex fn vs(input: VertexIn) -> VertexOut {
  let relative = input.worldPosition - view.focus.xyz;
  var output: VertexOut;
  output.position = vec4<f32>(
    dot(relative, view.rightScale.xyz) * view.rightScale.w,
    dot(relative, view.upScale.xyz) * view.upScale.w,
    clamp(0.5 + dot(relative, view.forwardDepth.xyz) * view.forwardDepth.w, 0.0, 1.0),
    1.0,
  );
  output.linearContribution = input.linearContribution;
  return output;
}
fn linearToSrgb(value: vec3<f32>) -> vec3<f32> {
  let low = value * 12.92;
  let high = 1.055 * pow(max(value, vec3<f32>(0.0)), vec3<f32>(1.0 / 2.4)) - vec3<f32>(0.055);
  return select(high, low, value <= vec3<f32>(0.0031308));
}
@fragment fn fs(input: VertexOut) -> @location(0) vec4<f32> {
  let nonnegative = max(input.linearContribution, vec3<f32>(0.0));
  let mapped = nonnegative / (vec3<f32>(1.0) + nonnegative);
  return vec4<f32>(linearToSrgb(mapped), 1.0);
}
`;

function setStatus(message: string, state: 'running' | 'ready' | 'error'): void {
  status!.textContent = message;
  status!.dataset.state = state;
}

function gpuBytes(values: Float32Array): Uint8Array<ArrayBuffer> {
  const output = new Uint8Array(new ArrayBuffer(values.byteLength));
  output.set(new Uint8Array(values.buffer, values.byteOffset, values.byteLength));
  return output;
}

function safeDestroy(resource: { destroy(): void } | undefined): void {
  try { resource?.destroy(); } catch { /* cleanup after loss */ }
}

async function withScopes<T>(device: GPUDevice, label: string, create: () => T): Promise<T> {
  let validation = false;
  let oom = false;
  let failed = false;
  let cause: unknown;
  let value!: T;
  const errors: unknown[] = [];
  try {
    device.pushErrorScope('validation');
    validation = true;
    device.pushErrorScope('out-of-memory');
    oom = true;
    value = create();
  } catch (error) {
    failed = true;
    cause = error;
  }
  const pending: Promise<GPUError | null>[] = [];
  if (oom) { try { pending.push(device.popErrorScope()); } catch (error) { errors.push(error); } }
  if (validation) { try { pending.push(device.popErrorScope()); } catch (error) { errors.push(error); } }
  for (const result of await Promise.allSettled(pending)) {
    if (result.status === 'rejected') errors.push(result.reason);
    else if (result.value) errors.push(result.value);
  }
  if (failed || errors.length) {
    const details = errors.map(error => error instanceof Error ? error.message : String(error)).join('; ');
    throw new Error(label + ' failed' + (details ? ': ' + details : ''), { cause: failed ? cause : errors[0] });
  }
  return value;
}

function vector(a: readonly number[], b: readonly number[]): [number, number, number] {
  return [a[0]! - b[0]!, a[1]! - b[1]!, a[2]! - b[2]!];
}
function normalize(v: readonly number[]): [number, number, number] {
  const length = Math.hypot(v[0]!, v[1]!, v[2]!);
  return [v[0]! / length, v[1]! / length, v[2]! / length];
}
function cross(a: readonly number[], b: readonly number[]): [number, number, number] {
  return [a[1]! * b[2]! - a[2]! * b[1]!, a[2]! * b[0]! - a[0]! * b[2]!, a[0]! * b[1]! - a[1]! * b[0]!];
}

async function start(): Promise<() => void> {
  if (!navigator.gpu) throw new Error('WebGPU is unavailable');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('No WebGPU adapter is available');
  const device = await adapter.requestDevice();
  const context = canvas!.getContext('webgpu');
  if (!context) {
    device.destroy();
    throw new Error('Could not create a WebGPU canvas context');
  }
  const format = navigator.gpu.getPreferredCanvasFormat();
  try {
    context.configure({ device, format, alphaMode: 'opaque' });
  } catch (error) {
    try { device.destroy(); } catch { /* configuration failed */ }
    throw error;
  }

  const buffers: GPUBuffer[] = [];
  const controller = createTerraPatchGiGlbSceneController({
    historyWeight: 0.6,
    spatialFilter: { radius: 5, minNormalDot: -0.25 },
    surfaceInterpolation: { radius: 5, minNormalDot: -0.25 },
  });
  const depthTarget = createTerraPatchGiGlbResourceController<GPUTexture>({
    create: async (width, height) => withScopes(device, 'demo depth target', () =>
      device.createTexture({
        label: 'GLB patch visual depth',
        size: { width, height, depthOrArrayLayers: 1 },
        format: 'depth24plus',
        usage: GPUTextureUsage.RENDER_ATTACHMENT,
      }),
    ),
    destroy: safeDestroy,
  });
  let cleaned = false;
  let stopped = false;
  let deviceLost = false;
  let observer: ResizeObserver | undefined;
  let scheduler: ReturnType<typeof createTerraPatchGiGlbRenderScheduler> | undefined;
  let requestRender: () => void = () => {};
  let onInput: () => void = () => {};
  let targetWidth = 0;
  let targetHeight = 0;
  let diagnostics: string[] = [];
  const onUncaptured = (event: Event) => {
    const message = (event as GPUUncapturedErrorEvent).error.message;
    diagnostics.push(message);
  };
  const cleanup = (destroyDevice: boolean): void => {
    if (cleaned) return;
    cleaned = true;
    stopped = true;
    observer?.disconnect();
    scheduler?.dispose();
    window.removeEventListener('resize', requestRender);
    for (const input of [lightX!, lightY!, lightZ!, intensity!, blockerX!, blockerZ!, indirectOnly!]) {
      input.removeEventListener('input', onInput);
    }
    device.removeEventListener('uncapturederror', onUncaptured);
    depthTarget.dispose();
    controller.dispose();
    for (const buffer of buffers) safeDestroy(buffer);
    buffers.length = 0;
    try { context!.unconfigure(); } catch { /* device loss */ }
    if (destroyDevice) safeDestroy(device);
  };
  void device.lost.then(info => {
    deviceLost = true;
    cleanup(false);
    setStatus('WebGPU device lost: ' + (info.message || 'device lost'), 'error');
  });
  device.addEventListener('uncapturederror', onUncaptured);

  const assertActive = (): void => {
    if (stopped || deviceLost) throw new Error('demo GPU device is unavailable');
  };
  const createBuffer = (label: string, size: number, usage: GPUBufferUsageFlags): GPUBuffer => {
    const buffer = device.createBuffer({ label, size, usage });
    buffers.push(buffer);
    return buffer;
  };
  const clearCanvas = (): void => {
    if (stopped || deviceLost) return;
    try {
      const encoder = device.createCommandEncoder({ label: 'clear invalid GI visualization' });
      const pass = encoder.beginRenderPass({
        colorAttachments: [{
          view: context!.getCurrentTexture().createView(),
          clearValue: { r: 0.035, g: 0.05, b: 0.075, a: 1 },
          loadOp: 'clear',
          storeOp: 'store',
        }],
      });
      pass.end();
      device.queue.submit([encoder.finish()]);
    } catch { /* status still reports the original error */ }
  };

  try {
    const parsed = parseStaticSceneGLB(
      createViewerPatchGiEmissiveSampleGlb(),
      undefined,
      { emissiveStrengthHandling: 'external' },
    );
    const initial = prepareViewerPatchGiScene(parsed);
    const patchCount = initial.patches.length;
    if (patchCount < 1 || patchCount > 128 || initial.blockerTriangles.length > 256) {
      throw new Error('sample exceeds the GI demo caps');
    }
    const casterNode = parsed.scene.meshInstances.find(instance => instance.meshIndex === 1)?.node;
    if (!casterNode) throw new Error('sample GLB is missing the movable OPAQUE cube instance');
    const casterBaseMatrix = new Float32Array(casterNode.localMatrix);
    const setupBuffers = await withScopes(device, 'GI visual buffers', () => ({
      vertexBuffer: createBuffer(
        'flat per-patch direct + one-bounce contributions',
        patchCount * 3 * 6 * 4,
        GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
      ),
      viewBuffer: createBuffer('GI demo camera basis', 64, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST),
    }));
    const vertexBuffer = setupBuffers.vertexBuffer;
    const viewBuffer = setupBuffers.viewBuffer;
    assertActive();
    const module = device.createShaderModule({ label: 'flat patch GI visualization shader', code: shader });
    const pipeline = await withScopes(device, 'GI visual render pipeline', () =>
      device.createRenderPipeline({
        label: 'flat OPAQUE patch direct and one-bounce pipeline',
        layout: 'auto',
        vertex: {
          module, entryPoint: 'vs',
          buffers: [{
            arrayStride: 24,
            attributes: [
              { shaderLocation: 0, offset: 0, format: 'float32x3' },
              { shaderLocation: 1, offset: 12, format: 'float32x3' },
            ],
          }],
        },
        fragment: { module, entryPoint: 'fs', targets: [{ format }] },
        primitive: { topology: 'triangle-list', cullMode: 'none' },
        depthStencil: { format: 'depth24plus', depthWriteEnabled: true, depthCompare: 'less' },
      }),
    );
    assertActive();
    const compilation = await module.getCompilationInfo();
    assertActive();
    const shaderErrors = compilation.messages.filter(message => message.type === 'error');
    if (shaderErrors.length) throw new Error('render shader compilation failed: ' + shaderErrors.map(value => value.message).join('; '));
    const bindGroup = await withScopes(device, 'GI visual camera bind group', () =>
      device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [{ binding: 0, resource: { buffer: viewBuffer } }],
      }),
    );
    assertActive();

    const fit = 30;
    const focus = [0, 3, 0] as const;
    const eye = [26, 25, 32] as const;
    const forward = normalize(vector(focus, eye));
    const right = normalize(cross(forward, [0, 1, 0]));
    const up = normalize(cross(right, forward));
    const ensureDepth = async (): Promise<boolean> => {
      const ratio = Math.min(window.devicePixelRatio || 1, 2);
      const width = Math.min(device.limits.maxTextureDimension2D, Math.max(1, Math.floor(canvas!.clientWidth * ratio)));
      const height = Math.min(device.limits.maxTextureDimension2D, Math.max(1, Math.floor(canvas!.clientHeight * ratio)));
      if (width === targetWidth && height === targetHeight && depthTarget.current) return true;
      const candidate = await depthTarget.resize(width, height);
      assertActive();
      if (!candidate) return false;
      canvas!.width = width;
      canvas!.height = height;
      targetWidth = width;
      targetHeight = height;
      return true;
    };

    const updateLabels = (): void => {
      labels.x!.textContent = Number(lightX!.value).toFixed(1);
      labels.y!.textContent = Number(lightY!.value).toFixed(1);
      labels.z!.textContent = Number(lightZ!.value).toFixed(1);
      labels.intensity!.textContent = Number(intensity!.value).toFixed(0);
      labels.blockerX!.textContent = Number(blockerX!.value).toFixed(1);
      labels.blockerZ!.textContent = Number(blockerZ!.value).toFixed(1);
    };

    const render = async (): Promise<void> => {
      assertActive();
      if (!await ensureDepth()) return;
      assertActive();
      const lightPosition = [Number(lightX!.value), Number(lightY!.value), Number(lightZ!.value)] as const;
      const lightIntensity = Number(intensity!.value);
      const offsetX = Number(blockerX!.value);
      const offsetZ = Number(blockerZ!.value);
      if (![...lightPosition, lightIntensity, offsetX, offsetZ].every(Number.isFinite)) {
        throw new Error('light and blocker controls must remain finite');
      }
      const moved = new Float32Array(casterBaseMatrix);
      moved[12] = casterBaseMatrix[12]! + offsetX;
      moved[14] = casterBaseMatrix[14]! + offsetZ;
      casterNode.setLocalMatrix(moved);

      const directLight = {
        kind: 'point' as const,
        light: {
          position: lightPosition,
          intensity: [lightIntensity, lightIntensity, lightIntensity] as const,
        },
      };
      const sampleSource = prepareViewerPatchGiScene(parsed);
      const samples = sampleSource.patches.map(patch => ({
        position: [
          Math.fround(patch.center[0] + patch.normal[0] * 0.05),
          Math.fround(patch.center[1] + patch.normal[1] * 0.05),
          Math.fround(patch.center[2] + patch.normal[2] * 0.05),
        ] as const,
        normal: patch.normal,
      }));
      const frame = controller.evaluate(parsed, samples, { directLight });
      if (frame.patchCount !== patchCount) throw new Error('scene topology changed beyond the demo capacity');
      const mode = indirectOnly!.checked ? 'indirect-only' as const : 'direct-plus-indirect' as const;
      const visual = packTerraPatchGiGlbVisualVertices(frame, mode);
      device.queue.writeBuffer(vertexBuffer, 0, gpuBytes(visual.vertices));

      const view = new Float32Array(16);
      view.set([right[0], right[1], right[2], 2 / (fit * canvas!.width / canvas!.height)], 0);
      view.set([up[0], up[1], up[2], 2 / fit], 4);
      view.set([forward[0], forward[1], forward[2], 1 / 60], 8);
      view.set([focus[0], focus[1], focus[2], 0], 12);
      device.queue.writeBuffer(viewBuffer, 0, gpuBytes(view));

      const encoder = device.createCommandEncoder({ label: 'draw patch GI sample without CPU readback' });
      const pass = encoder.beginRenderPass({
        colorAttachments: [{
          view: context!.getCurrentTexture().createView(),
          clearValue: { r: 0.035, g: 0.05, b: 0.075, a: 1 },
          loadOp: 'clear',
          storeOp: 'store',
        }],
        depthStencilAttachment: {
          view: depthTarget.current!.createView(),
          depthClearValue: 1,
          depthLoadOp: 'clear',
          depthStoreOp: 'store',
        },
      });
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bindGroup);
      pass.setVertexBuffer(0, vertexBuffer);
      pass.draw(visual.vertexCount);
      pass.end();
      device.queue.submit([encoder.finish()]);
      if (diagnostics.length) {
        const message = diagnostics.join('; ');
        diagnostics = [];
        throw new Error(message);
      }
      const modeText = indirectOnly!.checked ? 'indirect-only' : 'direct + one bounce';
      setStatus(
        'Ready · ' + frame.patchCount + ' OPAQUE GLB triangles · ' + frame.blockerCount +
          ' blockers · ' + (frame.hasOutgoingSource ? 'direct/emissive sources present' : 'no outgoing sources') +
          ' · ' + (frame.usedTemporalHistory ? 'unchanged-snapshot history' : 'history reset') +
          ' · ' + modeText + ' · CPU patch controller, flat centroid colors, no ambient/IBL, no frame readback',
        'ready',
      );
    };

    scheduler = createTerraPatchGiGlbRenderScheduler(
      render,
      error => {
        clearCanvas();
        if (!stopped && !deviceLost) {
          setStatus('GI frame rejected · ' + (error instanceof Error ? error.message : String(error)) +
            ' · no ambient fallback was rendered', 'error');
        }
      },
    );
    requestRender = (): void => { if (!stopped) scheduler?.request(); };
    onInput = (): void => { updateLabels(); requestRender(); };
    for (const input of [lightX!, lightY!, lightZ!, intensity!, blockerX!, blockerZ!, indirectOnly!]) {
      input.addEventListener('input', onInput);
    }
    window.addEventListener('resize', requestRender);
    if (typeof ResizeObserver !== 'undefined') {
      observer = new ResizeObserver(requestRender);
      observer.observe(canvas!);
    }
    updateLabels();
    setStatus('Preparing selected GLB and bounded GI patch snapshot…', 'running');
    requestRender();
    return () => cleanup(true);
  } catch (error) {
    cleanup(true);
    throw error;
  }
}

setStatus('Requesting WebGPU…', 'running');
void start().then(dispose => window.addEventListener('pagehide', dispose, { once: true })).catch(error => {
  setStatus('Demo unavailable · ' + (error instanceof Error ? error.message : String(error)), 'error');
});
