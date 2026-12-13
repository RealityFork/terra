import {
  createTerraPatchDiffuseGiGpuPass,
} from '../../../../src/terra/gi/patch/patch-diffuse-gi-gpu.ts';
import {
  createTerraTemporalHistoryGpu,
  type TerraTemporalHistoryGpu,
} from '../../../../src/terra/gi/temporal/gi-temporal-history-gpu.ts';
import {
  PATCH_GI_VISUAL_BASE_PATCHES,
  PATCH_GI_VISUAL_BLOCKERS,
  makePatchGiVisualFramePatchesForSource,
  type PatchGiVisualLightSource,
} from './patch-diffuse-gi-visual-scene.ts';
import { packTerraPatchGiPatches } from '../../../../src/terra/gi/patch/patch-diffuse-gi.ts';
import {
  assertTerraDemoSetupActive,
  createTerraDemoLifecycle,
  startTerraDemoWithPagehide,
  disposeTerraDemoResources,
  type TerraDemoLifecycle,
} from './gi-demo-lifecycle.ts';

const canvas = document.querySelector<HTMLCanvasElement>('#canvas');
const status = document.querySelector<HTMLElement>('#status');
const lightSource = document.querySelector<HTMLSelectElement>('#light-source');
const lightX = document.querySelector<HTMLInputElement>('#light-x');
const lightZ = document.querySelector<HTMLInputElement>('#light-z');
const animateLight = document.querySelector<HTMLInputElement>('#animate-light');
const useHistory = document.querySelector<HTMLInputElement>('#history-toggle');
const blockerToggle = document.querySelector<HTMLInputElement>('#blocker-toggle');
const viewMode = document.querySelector<HTMLSelectElement>('#view-mode');
const lightLabel = document.querySelector<HTMLElement>('#light-position');
if (!canvas || !status || !lightSource || !lightX || !lightZ || !animateLight || !useHistory || !blockerToggle || !viewMode || !lightLabel) {
  throw new Error('Temporal GI demo page is missing a required control.');
}

const STORAGE = 0x80;
const COPY_DST = 0x08;
const HISTORY_OPTIONS = Object.freeze({
  historyWeight: 0.88,
  depthThreshold: 0.025,
  normalDotThreshold: 0.85,
  neighborhoodClampExpansion: 0.6,
});
const canvasFormat = navigator.gpu?.getPreferredCanvasFormat() ?? 'bgra8unorm';

const renderShader = `
struct Patch {
  centerArea: vec4<f32>, normal: vec4<f32>, albedo: vec4<f32>, radiance: vec4<f32>,
}
struct View { map: vec4<f32>, mode: u32, pad0: u32, pad1: u32, pad2: u32 }
@group(0) @binding(0) var<storage, read> patches: array<Patch>;
@group(0) @binding(1) var<storage, read> bounce: array<vec4<f32>>;
@group(0) @binding(2) var<uniform> view: View;
struct Out { @builtin(position) position: vec4<f32>, @location(0) radiance: vec3<f32> }
@vertex fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) instance: u32) -> Out {
  let corners = array<vec2<f32>, 6>(
    vec2<f32>(-0.24, -0.16), vec2<f32>(0.24, -0.16), vec2<f32>(0.24, 0.16),
    vec2<f32>(-0.24, -0.16), vec2<f32>(0.24, 0.16), vec2<f32>(-0.24, 0.16),
  );
  let patchRecord = patches[instance];
  let corner = corners[vi];
  var out: Out;
  let x = patchRecord.centerArea.x + corner.x;
  let z = patchRecord.centerArea.z + corner.y;
  out.position = vec4<f32>(x * view.map.x + view.map.z, z * view.map.y + view.map.w, 0.5, 1.0);
  let direct = patchRecord.radiance.xyz;
  let indirect = bounce[instance].xyz;
  if (view.mode == 0u) { out.radiance = direct; }
  else if (view.mode == 1u) { out.radiance = indirect; }
  else { out.radiance = direct + indirect; }
  return out;
}
fn linearToSrgb(value: vec3<f32>) -> vec3<f32> {
  let low = value * 12.92;
  let high = 1.055 * pow(max(value, vec3<f32>(0.0)), vec3<f32>(1.0 / 2.4)) - vec3<f32>(0.055);
  return select(high, low, value <= vec3<f32>(0.0031308));
}
@fragment fn fs(input: Out) -> @location(0) vec4<f32> {
  let radiance = max(input.radiance, vec3<f32>(0.0));
  let mapped = radiance / (vec3<f32>(1.0) + radiance);
  return vec4<f32>(linearToSrgb(mapped), 1.0);
}
`;

function bufferBytes(values: Float32Array): Uint8Array<ArrayBuffer> {
  const result = new Uint8Array(new ArrayBuffer(values.byteLength));
  result.set(new Uint8Array(values.buffer, values.byteOffset, values.byteLength));
  return result;
}
function setView(buffer: GPUBuffer, mode: number): void {
  const bytes = new ArrayBuffer(32);
  new Float32Array(bytes).set([0.42, 0.42, 0, -0.02]);
  new DataView(bytes).setUint32(16, mode, true);
  const packed = new Uint8Array(bytes);
  device.queue.writeBuffer(buffer, 0, packed);
}
function setStatus(message: string, state: 'running' | 'ready' | 'error'): void {
  status!.textContent = message;
  status!.dataset.state = state;
}
function updateSourceControls(): void {
  const pointSource = lightSource!.value === 'point';
  lightX!.disabled = !pointSource;
  lightZ!.disabled = !pointSource;
  animateLight!.disabled = !pointSource;
}
lightSource.addEventListener('change', updateSourceControls);
updateSourceControls();

let device: GPUDevice;
let pageHidden = false;
let activeLifecycle: TerraDemoLifecycle | undefined;

async function start(): Promise<() => Promise<void>> {
  if (pageHidden) throw new Error('Demo page was hidden before GPU setup started');
  if (!navigator.gpu) throw new Error('WebGPU is unavailable');
  const adapter = await navigator.gpu.requestAdapter();
  if (pageHidden) throw new Error('Demo page was hidden during adapter setup');
  if (!adapter) throw new Error('No WebGPU adapter is available');
  device = await adapter.requestDevice();
  if (pageHidden) {
    device.destroy();
    throw new Error('Demo page was hidden during device setup');
  }
  const context = canvas!.getContext('webgpu');
  if (!context) { device.destroy(); throw new Error('Could not create a WebGPU canvas context'); }
  try {
    context.configure({ device, format: canvasFormat, alphaMode: 'opaque' });
  } catch (error) {
    try { context.unconfigure(); } catch { /* configure did not complete */ }
    try { device.destroy(); } catch { /* preserve configure failure */ }
    throw error;
  }

  let raf = 0;
  const owned: GPUBuffer[] = [];
  let giPass: Awaited<ReturnType<typeof createTerraPatchDiffuseGiGpuPass>> | undefined;
  let history: TerraTemporalHistoryGpu | undefined;
  let lifecycle!: TerraDemoLifecycle;
  const diagnostics: string[] = [];
  const onUncaptured = (event: Event): void => {
    if (lifecycle?.stopped) return;
    const message = (event as GPUUncapturedErrorEvent).error.message;
    diagnostics.push(message);
    setStatus('GPU error: ' + message, 'error');
  };
  const cleanupResources = (): Promise<void> => disposeTerraDemoResources([
    async () => { await history?.dispose(); },
    () => { giPass?.dispose(); },
    ...owned.slice().reverse().map((buffer) => () => buffer.destroy()),
    () => { try { context.unconfigure(); } catch { /* context already lost */ } },
    () => { try { device.destroy(); } catch { /* device loss cleanup */ } },
  ]);
  lifecycle = createTerraDemoLifecycle(() => {
    cancelAnimationFrame(raf);
    device.removeEventListener('uncapturederror', onUncaptured);
    return cleanupResources();
  });
  activeLifecycle = lifecycle;
  if (pageHidden) void lifecycle.notifyPageHidden();
  device.addEventListener('uncapturederror', onUncaptured);
  void device.lost.then((info) => {
    if (!lifecycle.stopped) {
      setStatus('GPU device lost: ' + info.message, 'error');
      void lifecycle.notifyDeviceLost().catch(() => {});
    }
  });

  try {
  const makeBuffer = (label: string, size: number, usage: GPUBufferUsageFlags): GPUBuffer => {
    const result = device.createBuffer({ label, size, usage });
    owned.push(result);
    return result;
  };
  const patches = PATCH_GI_VISUAL_BASE_PATCHES;
  const patchBuffer = makeBuffer('temporal GI render patch records', patches.length * 64, STORAGE | COPY_DST);
  const viewBuffer = makeBuffer('temporal GI view controls', 32, GPUBufferUsage.UNIFORM | COPY_DST);
  const pixels = patches.length;
  const depthBuffer = makeBuffer(
    'patch depth samples',
    pixels * 4,
    STORAGE | GPUBufferUsage.COPY_SRC | COPY_DST,
  );
  const normalsBuffer = makeBuffer(
    'patch normal samples',
    pixels * 16,
    STORAGE | GPUBufferUsage.COPY_SRC | COPY_DST,
  );
  const historyUvBuffer = makeBuffer('identity patch history UV', pixels * 8, STORAGE | COPY_DST);
  const depth = new Float32Array(pixels);
  const normals = new Float32Array(pixels * 4);
  const uv = new Float32Array(pixels * 2);
  for (let index = 0; index < pixels; index += 1) {
    const patch = patches[index]!;
    depth[index] = Math.max(0, Math.min(1, (patch.center[2] + 2) / 4));
    normals.set([patch.normal[0], patch.normal[1], patch.normal[2], 0], index * 4);
    uv.set([(index + 0.5) / pixels, 0.5], index * 2);
  }
  device.queue.writeBuffer(depthBuffer, 0, bufferBytes(depth));
  device.queue.writeBuffer(normalsBuffer, 0, bufferBytes(normals));
  device.queue.writeBuffer(historyUvBuffer, 0, bufferBytes(uv));

  giPass = await createTerraPatchDiffuseGiGpuPass(device, patches.length, PATCH_GI_VISUAL_BLOCKERS.length);
  assertTerraDemoSetupActive(lifecycle);
  history = await createTerraTemporalHistoryGpu(device, {
    width: pixels,
    height: 1,
    buffers: {
      currentRadiance: giPass.outputBuffer,
      currentDepth: depthBuffer,
      currentNormals: normalsBuffer,
      historyUv: historyUvBuffer,
    },
    options: HISTORY_OPTIONS,
  });
  assertTerraDemoSetupActive(lifecycle);

  const renderModule = device.createShaderModule({ label: 'patch GI temporal visualization shader', code: renderShader });
  const compile = await renderModule.getCompilationInfo();
  assertTerraDemoSetupActive(lifecycle);
  const errors = compile.messages.filter((message) => message.type === 'error');
  if (errors.length) throw new Error('Patch render WGSL compilation failed: ' + errors.map((error) => error.message).join('; '));
  device.pushErrorScope('validation');
  const renderPipeline = device.createRenderPipeline({
    label: 'patch GI temporal render',
    layout: 'auto',
    vertex: { module: renderModule, entryPoint: 'vs' },
    fragment: { module: renderModule, entryPoint: 'fs', targets: [{ format: canvasFormat }] },
    primitive: { topology: 'triangle-list', cullMode: 'none' },
  });
  const pipelineError = await device.popErrorScope();
  assertTerraDemoSetupActive(lifecycle);
  if (pipelineError) throw new Error('Render pipeline validation failed: ' + pipelineError.message);

  const resizeCanvas = (): void => {
    const ratio = Math.min(window.devicePixelRatio || 1, 2);
    const width = Math.max(1, Math.floor(canvas!.clientWidth * ratio));
    const height = Math.max(1, Math.floor(canvas!.clientHeight * ratio));
    if (canvas!.width !== width || canvas!.height !== height) {
      canvas!.width = width;
      canvas!.height = height;
    }
  };
  let historyWasEnabled = useHistory!.checked;
  let blockerWasEnabled = blockerToggle!.checked;
  let sourceWasEnabled = lightSource!.value;
  const startTime = performance.now();

  const renderFrame = (): void => {
    if (lifecycle.stopped) return;
    try {
      resizeCanvas();
      const sourceValue = lightSource!.value;
      if (sourceValue !== 'point' && sourceValue !== 'directional') throw new Error('Unknown direct-light source');
      const source: PatchGiVisualLightSource = sourceValue;
      const animate = source === 'point' && animateLight!.checked;
      const t = (performance.now() - startTime) * 0.001;
      const baseX = Number(lightX!.value);
      const baseZ = Number(lightZ!.value);
      const x = baseX + (animate ? 0.85 * Math.sin(t * 0.7) : 0);
      const z = baseZ + (animate ? 0.45 * Math.cos(t * 0.7) : 0);
      if (!Number.isFinite(x) || !Number.isFinite(z)) throw new Error('Point-light controls must be finite');
      lightLabel!.textContent = source === 'directional'
        ? 'direction=(0.55, 0, 0.83)'
        : 'x=' + x.toFixed(2) + ', z=' + z.toFixed(2);

      const blockerEnabled = blockerToggle!.checked;
      const blockers = blockerEnabled ? PATCH_GI_VISUAL_BLOCKERS : [];
      const framePatches = makePatchGiVisualFramePatchesForSource(source, x, z, blockerEnabled);
      const packedPatches = packTerraPatchGiPatches(framePatches);
      device.queue.writeBuffer(patchBuffer, 0, bufferBytes(packedPatches));
      giPass!.encode(framePatches, blockers);

      const enabled = useHistory!.checked;
      if (enabled !== historyWasEnabled || blockerEnabled !== blockerWasEnabled || sourceValue !== sourceWasEnabled) {
        history!.reset();
        historyWasEnabled = enabled;
        blockerWasEnabled = blockerEnabled;
        sourceWasEnabled = sourceValue;
      }
      const output = history!.submitFrame(enabled
        ? HISTORY_OPTIONS
        : { ...HISTORY_OPTIONS, historyWeight: 0 });
      setView(viewBuffer, viewMode!.value === 'direct' ? 0 : viewMode!.value === 'indirect' ? 1 : 2);

      const renderBind = device.createBindGroup({
        label: 'patch cards with current direct and temporal indirect light',
        layout: renderPipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: patchBuffer } },
          { binding: 1, resource: { buffer: output } },
          { binding: 2, resource: { buffer: viewBuffer } },
        ],
      });
      const encoder = device.createCommandEncoder({ label: 'patch GI temporal render' });
      const pass = encoder.beginRenderPass({ colorAttachments: [{
        view: context.getCurrentTexture().createView(),
        clearValue: { r: 0.035, g: 0.05, b: 0.075, a: 1 },
        loadOp: 'clear',
        storeOp: 'store',
      }] });
      pass.setPipeline(renderPipeline);
      pass.setBindGroup(0, renderBind);
      pass.draw(6, pixels);
      pass.end();
      device.queue.submit([encoder.finish()]);
      if (diagnostics.length) throw new Error(diagnostics.join('; '));
      setStatus(
        (source === 'point' ? 'Point' : 'Directional') + ' direct (CPU) · one-bounce GPU patch GI · GPU temporal history ' + (enabled ? 'ON' : 'OFF') +
        (enabled && animate ? ' · moving-light lag expected' : '') +
        ' · patch-space history, identity UV · source/blocker toggle resets history · no per-frame readback',
        'ready',
      );
      raf = requestAnimationFrame(renderFrame);
    } catch (error) {
      setStatus('Demo stopped: ' + (error instanceof Error ? error.message : String(error)), 'error');
      void lifecycle.dispose().catch(() => {});
    }
  };
  assertTerraDemoSetupActive(lifecycle);
  lifecycle.markReady();
  raf = requestAnimationFrame(renderFrame);

  return () => lifecycle.dispose();
  } catch (error) {
    try { await lifecycle.dispose(); } catch (cleanupError) {
      throw new AggregateError([error, cleanupError], 'Temporal GI setup and rollback both failed');
    }
    throw error;
  }
}

setStatus('Requesting WebGPU adapter…', 'running');
void startTerraDemoWithPagehide(window, () => {
  pageHidden = true;
  void activeLifecycle?.notifyPageHidden().catch(() => {});
}, start).catch((error: unknown) => {
  setStatus('Could not start temporal GI demo: ' + (error instanceof Error ? error.message : String(error)), 'error');
});
