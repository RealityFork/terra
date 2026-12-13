import {
  packTerraPatchGiGlbWorldTriangleVertices,
  prepareTerraPatchGiGlbFrameSnapshot,
} from '../src/terra/gi/patch/patch-gi-glb-render.ts';
import {
  createTerraPatchGiGlbRenderScheduler,
  createTerraPatchGiGlbResourceController,
  type TerraPatchGiGlbRenderScheduler,
  type TerraPatchGiGlbResourceController,
} from '../src/terra/gi/patch/patch-gi-glb-render-lifecycle.ts';
import { createTerraPatchDiffuseGiGpuPass } from '../src/terra/gi/patch/patch-diffuse-gi-gpu.ts';
import { createTerraTemporalGpuPass, type TerraTemporalGpuPass } from '../src/terra/gi/temporal/gi-temporal-accumulation-gpu.ts';
import {
  areTerraPatchGiTemporalSignaturesEqual,
  createTerraPatchGiTemporalSignature,
} from '../src/terra/gi/patch/patch-gi-temporal.ts';
import { parseStaticSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';
import { createViewerPatchGiEmissiveSampleGlb } from './support/terra/viewer/viewer-patch-gi-emissive-sample.ts';
import { prepareViewerPatchGiScene } from '../src/terra/viewer/viewer-patch-gi-scene-adapter.ts';

const canvas = document.querySelector<HTMLCanvasElement>('#canvas');
const status = document.querySelector<HTMLElement>('#status');
const lightX = document.querySelector<HTMLInputElement>('#light-x');
const lightY = document.querySelector<HTMLInputElement>('#light-y');
const lightZ = document.querySelector<HTMLInputElement>('#light-z');
const lightXValue = document.querySelector<HTMLOutputElement>('#light-x-value');
const lightYValue = document.querySelector<HTMLOutputElement>('#light-y-value');
const lightZValue = document.querySelector<HTMLOutputElement>('#light-z-value');
const lightIntensity = document.querySelector<HTMLInputElement>('#light-intensity');
const lightIntensityValue = document.querySelector<HTMLOutputElement>('#light-intensity-value');
const casterX = document.querySelector<HTMLInputElement>('#caster-x');
const casterZ = document.querySelector<HTMLInputElement>('#caster-z');
const patchLimit = document.querySelector<HTMLSelectElement>('#patch-limit');
const displayMode = document.querySelector<HTMLSelectElement>('#display-mode');
if (!canvas || !status || !lightX || !lightY || !lightZ || !lightIntensity || !casterX || !casterZ || !patchLimit ||
    !lightXValue || !lightYValue || !lightZValue || !lightIntensityValue || !displayMode) {
  throw new Error('GLB patch GI demo is missing a required control');
}

const renderShader = `
struct Patch {
  centerArea: vec4<f32>,
  normal: vec4<f32>,
  albedo: vec4<f32>,
  radiance: vec4<f32>,
}
struct View {
  rightScale: vec4<f32>,
  upScale: vec4<f32>,
  forwardDepth: vec4<f32>,
  focus: vec4<f32>,
  controls: vec4<f32>,
}
@group(0) @binding(0) var<storage, read> patches: array<Patch>;
@group(0) @binding(1) var<storage, read> bounce: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> triangleVertices: array<vec4<f32>>;
@group(0) @binding(3) var<uniform> view: View;

struct VertexOut {
  @builtin(position) position: vec4<f32>,
  @location(0) direct: vec3<f32>,
  @location(1) indirect: vec3<f32>,
  @location(2) baseColor: vec3<f32>,
}
@vertex fn vs(
  @builtin(vertex_index) vertexIndex: u32,
  @builtin(instance_index) patchIndex: u32,
) -> VertexOut {
  let world = triangleVertices[patchIndex * 3u + vertexIndex].xyz;
  let relative = world - view.focus.xyz;
  var out: VertexOut;
  out.position = vec4<f32>(
    dot(relative, view.rightScale.xyz) * view.rightScale.w,
    dot(relative, view.upScale.xyz) * view.upScale.w,
    clamp(0.5 + dot(relative, view.forwardDepth.xyz) * view.forwardDepth.w, 0.0, 1.0),
    1.0,
  );
  out.direct = patches[patchIndex].radiance.xyz;
  out.indirect = bounce[patchIndex].xyz;
  out.baseColor = patches[patchIndex].albedo.xyz;
  return out;
}
fn linearToSrgb(value: vec3<f32>) -> vec3<f32> {
  let low = value * 12.92;
  let high = 1.055 * pow(max(value, vec3<f32>(0.0)), vec3<f32>(1.0 / 2.4)) - vec3<f32>(0.055);
  return select(high, low, value <= vec3<f32>(0.0031308));
}
@fragment fn fs(input: VertexOut) -> @location(0) vec4<f32> {
  let mode = u32(view.controls.x);
  if (mode == 0u) {
    return vec4<f32>(linearToSrgb(input.baseColor), 1.0);
  }
  var linear = vec3<f32>(0.0);
  if (mode == 1u) { linear = input.direct; }
  else if (mode == 2u) { linear = input.indirect; }
  else { linear = input.direct + input.indirect; }
  // Display transform only. There is no ambient/IBL fill term.
  let nonnegative = max(linear, vec3<f32>(0.0));
  let mapped = nonnegative / (vec3<f32>(1.0) + nonnegative);
  return vec4<f32>(linearToSrgb(mapped), 1.0);
}
`;

function setStatus(message: string, state: 'running' | 'ready' | 'error'): void {
  status!.textContent = message;
  status!.dataset.state = state;
}

function safeDestroy(resource: { destroy(): void } | undefined): void {
  try { resource?.destroy(); } catch { /* idempotent cleanup and device loss */ }
}

function gpuBytes(values: Float32Array): Uint8Array<ArrayBuffer> {
  const result = new Uint8Array(new ArrayBuffer(values.byteLength));
  result.set(new Uint8Array(values.buffer, values.byteOffset, values.byteLength));
  return result;
}

async function withCreationScopes<T>(device: GPUDevice, label: string, operation: () => T): Promise<T> {
  let validationPushed = false;
  let oomPushed = false;
  let cause: unknown;
  let failed = false;
  let value!: T;
  const errors: unknown[] = [];
  try {
    device.pushErrorScope('validation');
    validationPushed = true;
    device.pushErrorScope('out-of-memory');
    oomPushed = true;
    value = operation();
  } catch (error) {
    failed = true;
    cause = error;
  }
  const pending: Promise<GPUError | null>[] = [];
  if (oomPushed) {
    try { pending.push(device.popErrorScope()); } catch (error) { errors.push(error); }
  }
  if (validationPushed) {
    try { pending.push(device.popErrorScope()); } catch (error) { errors.push(error); }
  }
  const settled = await Promise.allSettled(pending);
  for (const item of settled) {
    if (item.status === 'rejected') errors.push(item.reason);
    else if (item.value) errors.push(item.value);
  }
  if (failed || errors.length) {
    const details = errors.length ? ': ' + errors.map(error => error instanceof Error ? error.message : String(error)).join('; ') : '';
    throw new Error(label + ' failed' + details, { cause: failed ? cause : errors[0] });
  }
  return value;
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

  const colorFormat = navigator.gpu.getPreferredCanvasFormat();
  try {
    context.configure({ device, format: colorFormat, alphaMode: 'opaque' });
  } catch (error) {
    try { device.destroy(); } catch { /* configuration failed */ }
    throw error;
  }
  const buffers: GPUBuffer[] = [];
  let giPass: Awaited<ReturnType<typeof createTerraPatchDiffuseGiGpuPass>> | undefined;
  let temporalPass: TerraTemporalGpuPass | undefined;
  let renderScheduler: TerraPatchGiGlbRenderScheduler | undefined;
  let depthTargets: TerraPatchGiGlbResourceController<GPUTexture> | undefined;
  let stopped = false;
  let cleaned = false;
  let deviceLost = false;
  let observer: ResizeObserver | undefined;
  let depthWidth = 0;
  let depthHeight = 0;
  let requestRender: () => void = () => {};
  let onInput: () => void = () => {};
  const diagnostics: string[] = [];
  const onUncapturedError = (event: Event) => {
    const message = (event as GPUUncapturedErrorEvent).error.message;
    diagnostics.push(message);
    setStatus('WebGPU error: ' + message, 'error');
  };
  const cleanup = (destroyDevice: boolean): void => {
    if (cleaned) return;
    cleaned = true;
    stopped = true;
    observer?.disconnect();
    renderScheduler?.dispose();
    window.removeEventListener('resize', requestRender);
    for (const input of [lightX!, lightY!, lightZ!, lightIntensity!, casterX!, casterZ!, patchLimit!, displayMode!]) input.removeEventListener('input', onInput);
    device.removeEventListener('uncapturederror', onUncapturedError);
    for (const buffer of buffers) safeDestroy(buffer);
    buffers.length = 0;
    depthTargets?.dispose();
    depthTargets = undefined;
    temporalPass?.dispose();
    temporalPass = undefined;
    giPass?.dispose();
    giPass = undefined;
    try { context.unconfigure(); } catch { /* device loss */ }
    if (destroyDevice) {
      try { device.destroy(); } catch { /* device loss */ }
    }
  };
  void device.lost.then((info) => {
    deviceLost = true;
    stopped = true;
    cleanup(false);
    setStatus('GPU device lost: ' + (info.message || 'device lost') + ' · GPU resources released', 'error');
  });
  device.addEventListener('uncapturederror', onUncapturedError);

  const assertActive = (): void => {
    if (stopped || deviceLost) throw new Error('GPU demo is stopped because the device is unavailable');
  };
  const createBuffer = (label: string, size: number, usage: GPUBufferUsageFlags): GPUBuffer => {
    const buffer = device.createBuffer({ label, size, usage });
    buffers.push(buffer);
    return buffer;
  };
  depthTargets = createTerraPatchGiGlbResourceController<GPUTexture>({
    create: async (width, height) => withCreationScopes(device, 'GLB patch depth target allocation', () =>
      device.createTexture({
        label: 'GLB patch contribution depth',
        size: { width, height, depthOrArrayLayers: 1 },
        format: 'depth24plus',
        usage: GPUTextureUsage.RENDER_ATTACHMENT,
      }),
    ),
    destroy: safeDestroy,
  });

  try {
    const parsed = parseStaticSceneGLB(
      createViewerPatchGiEmissiveSampleGlb(),
      undefined,
      { emissiveStrengthHandling: 'external' },
    );
    const initial = prepareViewerPatchGiScene(parsed);
    const patchCount = initial.patches.length;
    const blockerCount = initial.blockerTriangles.length;
    const triangleVertexData = packTerraPatchGiGlbWorldTriangleVertices(initial.patches, initial.blockerTriangles);
    let acceptedGpuSignature: Float32Array | undefined;
    const casterNode = parsed.scene.meshInstances.find(instance => instance.meshIndex === 1)?.node;
    if (!casterNode) throw new Error('sample GLB is missing its second OPAQUE mesh instance');
    const casterBaseMatrix = new Float32Array(casterNode.localMatrix);
    giPass = await createTerraPatchDiffuseGiGpuPass(device, patchCount, blockerCount);
    assertActive();

    const setup = await withCreationScopes(device, 'GLB patch render buffers and pipeline', () => {
      const patchBuffer = createBuffer(
        'GLB patch direct radiance and material factors',
        patchCount * 64,
        GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      );
      const triangleBuffer = createBuffer(
        'GLB transformed world-space surface triangles',
        triangleVertexData.byteLength,
        GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      );
      const viewBuffer = createBuffer(
        'GLB patch viewer projection and contribution mode',
        80,
        GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      );
      const temporalDisplayBuffer = createBuffer(
        'GLB temporally filtered one-bounce radiance for display',
        patchCount * 16,
        GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      );
      const temporalCurrentDepth = createBuffer(
        'GLB temporal patch depth sentinel',
        patchCount * 4,
        GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      );
      const temporalCurrentNormals = createBuffer(
        'GLB temporal patch world normals',
        patchCount * 16,
        GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      );
      const temporalHistoryRadiance = createBuffer(
        'GLB temporal patch radiance history',
        patchCount * 16,
        GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      );
      const temporalHistoryUv = createBuffer(
        'GLB temporal patch identity reprojection UV',
        patchCount * 8,
        GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      );
      device.queue.writeBuffer(temporalCurrentDepth, 0, gpuBytes(new Float32Array(patchCount)));
      const identityUv = new Float32Array(patchCount * 2);
      for (let index = 0; index < patchCount; index += 1) {
        identityUv[index * 2] = (index + 0.5) / patchCount;
        identityUv[index * 2 + 1] = 0.5;
      }
      device.queue.writeBuffer(temporalHistoryUv, 0, gpuBytes(identityUv));
      device.queue.writeBuffer(triangleBuffer, 0, gpuBytes(triangleVertexData));

      const module = device.createShaderModule({ label: 'GLB one-bounce surface compositor', code: renderShader });
      const pipeline = device.createRenderPipeline({
        label: 'OPAQUE patch contribution render pass',
        layout: 'auto',
        vertex: { module, entryPoint: 'vs' },
        fragment: { module, entryPoint: 'fs', targets: [{ format: colorFormat }] },
        primitive: { topology: 'triangle-list', cullMode: 'none' },
        depthStencil: { format: 'depth24plus', depthWriteEnabled: true, depthCompare: 'less' },
      });
      const bindGroup = device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: patchBuffer } },
          { binding: 1, resource: { buffer: temporalDisplayBuffer } },
          { binding: 2, resource: { buffer: triangleBuffer } },
          { binding: 3, resource: { buffer: viewBuffer } },
        ],
      });
      return {
        patchBuffer, triangleBuffer, viewBuffer, temporalDisplayBuffer, temporalCurrentDepth,
        temporalCurrentNormals, temporalHistoryRadiance, temporalHistoryUv, pipeline, bindGroup, module,
      };
    });
    assertActive();
    const shaderInfo = await setup.module.getCompilationInfo();
    const shaderErrors = shaderInfo.messages.filter(item => item.type === 'error');
    if (shaderErrors.length) throw new Error('Render WGSL compilation failed: ' + shaderErrors.map(item => item.message).join('; '));
    assertActive();
    temporalPass = await createTerraTemporalGpuPass(device, {
      width: patchCount,
      height: 1,
      historyWidth: patchCount,
      historyHeight: 1,
      buffers: {
        currentRadiance: giPass.outputBuffer,
        currentDepth: setup.temporalCurrentDepth,
        currentNormals: setup.temporalCurrentNormals,
        historyRadiance: setup.temporalHistoryRadiance,
        historyDepth: setup.temporalCurrentDepth,
        historyNormals: setup.temporalCurrentNormals,
        historyUv: setup.temporalHistoryUv,
      },
      options: {
        historyWeight: 0.6,
        depthThreshold: 0,
        normalDotThreshold: 0.999,
        neighborhoodClampExpansion: 1e4,
      },
      historyValid: false,
    });
    assertActive();

    const ensureDepthTarget = async (): Promise<boolean> => {
      const pixelRatio = Math.min(window.devicePixelRatio || 1, 2);
      const wantedWidth = Math.min(device.limits.maxTextureDimension2D, Math.max(1, Math.floor(canvas!.clientWidth * pixelRatio)));
      const wantedHeight = Math.min(device.limits.maxTextureDimension2D, Math.max(1, Math.floor(canvas!.clientHeight * pixelRatio)));
      if (wantedWidth === depthWidth && wantedHeight === depthHeight && depthTargets!.current) return true;
      const candidate = await depthTargets!.resize(wantedWidth, wantedHeight);
      assertActive();
      if (!candidate) return false;
      // Publish canvas dimensions only after the replacement target was created successfully.
      canvas!.width = wantedWidth;
      canvas!.height = wantedHeight;
      depthWidth = wantedWidth;
      depthHeight = wantedHeight;
      return true;
    };

    const baseFit = 30;
    const focus = [0, 3, 0] as const;
    const eye = [26, 25, 32] as const;
    const normalize3 = (vector: readonly number[]): [number, number, number] => {
      const length = Math.hypot(vector[0]!, vector[1]!, vector[2]!);
      return [vector[0]! / length, vector[1]! / length, vector[2]! / length];
    };
    const cross3 = (a: readonly number[], b: readonly number[]): [number, number, number] => [
      a[1]! * b[2]! - a[2]! * b[1]!, a[2]! * b[0]! - a[0]! * b[2]!, a[0]! * b[1]! - a[1]! * b[0]!,
    ];
    const subtract3 = (a: readonly number[], b: readonly number[]): [number, number, number] =>
      [a[0]! - b[0]!, a[1]! - b[1]!, a[2]! - b[2]!];
    const forward = normalize3(subtract3(focus, eye));
    const right = normalize3(cross3(forward, [0, 1, 0]));
    const up = normalize3(cross3(right, forward));

    const updateLabels = (): void => {
      lightXValue!.textContent = Number(lightX!.value).toFixed(2);
      lightYValue!.textContent = Number(lightY!.value).toFixed(2);
      lightZValue!.textContent = Number(lightZ!.value).toFixed(2);
      lightIntensityValue!.textContent = Number(lightIntensity!.value).toFixed(0);
      document.querySelector<HTMLOutputElement>('#caster-x-value')!.textContent = Number(casterX!.value).toFixed(2);
      document.querySelector<HTMLOutputElement>('#caster-z-value')!.textContent = Number(casterZ!.value).toFixed(2);
    };
    const render = async (): Promise<void> => {
      assertActive();
      if (!await ensureDepthTarget()) return;
      assertActive();
      const position: [number, number, number] = [
        Number(lightX!.value), Number(lightY!.value), Number(lightZ!.value),
      ];
      const casterOffsetX = Number(casterX!.value);
      const casterOffsetZ = Number(casterZ!.value);
      if (!position.every(Number.isFinite) || !Number.isFinite(casterOffsetX) || !Number.isFinite(casterOffsetZ)) {
        throw new Error('Light and instance positions must be finite');
      }
      const movedMatrix = new Float32Array(casterBaseMatrix);
      movedMatrix[12] = casterBaseMatrix[12]! + casterOffsetX;
      movedMatrix[14] = casterBaseMatrix[14]! + casterOffsetZ;
      casterNode.setLocalMatrix(movedMatrix);
      const frame = prepareTerraPatchGiGlbFrameSnapshot(
        parsed,
        { kind: 'point', light: {
          position,
          intensity: [Number(lightIntensity!.value), Number(lightIntensity!.value), Number(lightIntensity!.value)],
        } },
        { maxPatches: Number(patchLimit!.value) },
      );
      if (frame.patches.length !== patchCount || frame.blockerTriangles.length !== blockerCount) {
        throw new Error('scene patch topology changed; this demo only supports its fixed small GLB topology');
      }

      // Direct radiance, blocker set, transformed vertices, and patch packing all come from one CPU frame snapshot.
      device.queue.writeBuffer(setup.patchBuffer, 0, gpuBytes(frame.packedPatches));
      device.queue.writeBuffer(setup.triangleBuffer, 0, gpuBytes(frame.packedWorldVertices));
      const normalData = new Float32Array(patchCount * 4);
      for (let index = 0; index < patchCount; index += 1) {
        const normal = frame.patches[index]!.normal;
        normalData.set([normal[0], normal[1], normal[2], 0], index * 4);
      }
      device.queue.writeBuffer(setup.temporalCurrentNormals, 0, gpuBytes(normalData));
      const temporalSignature = createTerraPatchGiTemporalSignature({
        patches: frame.patches,
        blockers: frame.blockerTriangles,
        sourceValues: [
          position[0], position[1], position[2], Number(lightIntensity!.value),
          casterOffsetX, casterOffsetZ, Number(patchLimit!.value),
        ],
      });
      const historyValid = areTerraPatchGiTemporalSignaturesEqual(acceptedGpuSignature, temporalSignature);
      temporalPass!.update({
        historyWeight: 0.6,
        depthThreshold: 0,
        normalDotThreshold: 0.999,
        neighborhoodClampExpansion: 1e4,
      }, historyValid);
      giPass!.encode(frame.patches, frame.blockerTriangles);
      const requestedModeIndex = displayMode!.value === 'base-color' ? 0 :
        displayMode!.value === 'direct-only' ? 1 :
        displayMode!.value === 'one-bounce-only' ? 2 :
        displayMode!.value === 'direct-plus-one-bounce' ? 3 : -1;
      if (requestedModeIndex < 0) throw new Error('Unsupported surface contribution mode');
      const modeIndex = frame.kind === 'base-color-fallback' ? 0 : requestedModeIndex;
      if (modeIndex < 0) throw new Error('Unsupported surface contribution mode');
      const viewBytes = new Float32Array(20);
      viewBytes.set([right[0], right[1], right[2], 2 / (baseFit * (canvas!.width / canvas!.height))], 0);
      viewBytes.set([up[0], up[1], up[2], 2 / baseFit], 4);
      viewBytes.set([forward[0], forward[1], forward[2], 1 / 60], 8);
      viewBytes.set([focus[0], focus[1], focus[2], 0], 12);
      viewBytes.set([modeIndex, 0, 0, 0], 16);
      device.queue.writeBuffer(setup.viewBuffer, 0, gpuBytes(viewBytes));

      const encoder = device.createCommandEncoder({ label: 'GLB one-bounce temporal filter and render frame' });
      temporalPass!.encode(encoder);
      const temporalBytes = patchCount * 16;
      encoder.copyBufferToBuffer(temporalPass!.outputBuffer, 0, setup.temporalHistoryRadiance, 0, temporalBytes);
      encoder.copyBufferToBuffer(temporalPass!.outputBuffer, 0, setup.temporalDisplayBuffer, 0, temporalBytes);
      const renderPass = encoder.beginRenderPass({
        colorAttachments: [{
          view: context!.getCurrentTexture().createView(),
          clearValue: { r: 0.035, g: 0.05, b: 0.075, a: 1 },
          loadOp: 'clear',
          storeOp: 'store',
        }],
        depthStencilAttachment: {
          view: depthTargets!.current!.createView(),
          depthClearValue: 1,
          depthLoadOp: 'clear',
          depthStoreOp: 'store',
        },
      });
      renderPass.setPipeline(setup.pipeline);
      renderPass.setBindGroup(0, setup.bindGroup);
      // Each instance is one actual transformed GLB triangle and reads its matching GPU bounce result.
      renderPass.draw(3, patchCount);
      renderPass.end();
      device.queue.submit([encoder.finish()]);
      acceptedGpuSignature = temporalSignature;
      if (diagnostics.length) throw new Error(diagnostics.join('; '));
      const modeLabel = frame.kind === 'base-color-fallback'
        ? 'base-color-only fallback'
        : (displayMode!.selectedOptions[0]?.textContent ?? displayMode!.value);
      const instanceLabel = 'instance offset=(' + casterOffsetX.toFixed(2) + ', ' + casterOffsetZ.toFixed(2) + ')';
      const statusMessage = frame.kind === 'base-color-fallback'
        ? 'GI fallback · ' + frame.fallbackReason + ' · ' + instanceLabel + ' · no direct or bounce term is displayed'
        : 'GPU render active · ' + patchCount + ' OPAQUE GLB surface patches · ' + blockerCount +
          ' blockers · ' + initial.emissivePatchCount + ' emissive source patches · ' + modeLabel +
          ' · CPU direct + GLB emission, GPU one bounce + bounded patch history (0.6 weight; resets on light/scene change) · ' +
          instanceLabel + ' · no ambient/IBL term';
      setStatus(statusMessage, 'ready');
    };

    renderScheduler = createTerraPatchGiGlbRenderScheduler(
      render,
      error => {
        if (!deviceLost && !stopped) {
          setStatus('Render stopped: ' + (error instanceof Error ? error.message : String(error)), 'error');
        }
      },
    );
    requestRender = (): void => {
      if (!stopped) renderScheduler?.request();
    };
    onInput = (): void => { updateLabels(); requestRender(); };
    for (const input of [lightX!, lightY!, lightZ!, lightIntensity!, casterX!, casterZ!, patchLimit!, displayMode!]) input.addEventListener('input', onInput);
    window.addEventListener('resize', requestRender);
    if (typeof ResizeObserver !== 'undefined') {
      observer = new ResizeObserver(requestRender);
      observer.observe(canvas!);
    }

    updateLabels();
    setStatus('Preparing emissive GLB sources and direct patch radiance, then submitting one GPU bounce…', 'running');
    requestRender();
    return () => cleanup(true);
  } catch (error) {
    cleanup(true);
    throw error;
  }
}

setStatus('Requesting a WebGPU adapter…', 'running');
void start()
  .then((dispose) => window.addEventListener('pagehide', dispose, { once: true }))
  .catch((error: unknown) => {
    setStatus('Could not start GLB GI demo: ' + (error instanceof Error ? error.message : String(error)), 'error');
  });
