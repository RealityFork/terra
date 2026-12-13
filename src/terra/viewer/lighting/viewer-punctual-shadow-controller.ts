import type { TerraPunctualViewerModeState } from '../../gltf/lighting/gltf-punctual-light-viewer-integration.ts';
import { terraPunctualViewerModeFallbackReason } from '../../gltf/lighting/gltf-punctual-light-viewer-integration.ts';
import type { TerraPunctualShadowSceneAdapter, TerraPunctualShadowSceneFrame, TerraPunctualShadowCasterDraw } from '../../gltf/lighting/gltf-punctual-shadow-scene-adapter.ts';
import type { TerraPunctualShadowViewerPipeline, TerraPunctualShadowViewerPipelines } from '../../gltf/lighting/gltf-punctual-shadow-viewer-renderer.ts';
import { createTerraPunctualShadowRequestEpoch, planTerraPunctualShadowViewerFrame,
  resolveTerraPunctualShadowViewerUiState, type TerraPunctualShadowViewerPlan,
  type TerraPunctualShadowViewerUiState } from '../../gltf/lighting/gltf-punctual-shadow-viewer-planner.ts';

export interface ViewerPunctualShadowInput {
  readonly device?: GPUDevice;
  readonly adapter?: TerraPunctualShadowSceneAdapter;
  readonly pipelines?: TerraPunctualShadowViewerPipelines;
  readonly sceneUniformBuffer?: GPUBuffer;
  readonly diffuseShUniformBuffer?: GPUBuffer;
  readonly sceneGeneration: number;
  readonly requested: boolean;
  readonly sourceValue: string;
  readonly punctualLightEnabled: boolean;
  readonly modes: TerraPunctualViewerModeState;
  readonly lightingMode: 'punctual-direct' | 'fallback';
  readonly animationTime?: number;
  getNodeWorldMatrix(nodeIndex: number): ArrayLike<number> | undefined;
}

export interface ViewerPunctualShadowFrameState {
  readonly frame?: TerraPunctualShadowSceneFrame;
  readonly plan?: TerraPunctualShadowViewerPlan;
  readonly pipeline?: TerraPunctualShadowViewerPipeline;
  readonly sceneGroup?: GPUBindGroup;
  readonly receiverGroup?: GPUBindGroup;
}

export interface ViewerPunctualShadowContext {
  read(): ViewerPunctualShadowInput;
  publish(state: ViewerPunctualShadowFrameState): void;
  setUi(state: Pick<TerraPunctualShadowViewerUiState, 'status'> & Partial<Pick<TerraPunctualShadowViewerUiState, 'disabled'>>): void;
}

export interface ViewerPunctualShadowController {
  /** Invalidate pending work whenever controls, device, or scene changes. */
  invalidate(): void;
  /** Clears the published frame and serially prepares a fresh selected source. */
  update(): Promise<void>;
  /** Encode caster draws before the current color pass. */
  encodeCasters(encoder: GPUCommandEncoder): void;
  /** Cancel pending work and retire scene caster buffers after the queue fence; reusable. */
  reset(): Promise<void>;
  /** Retires controller-owned GPU resources after pending work and the queue fence. */
  dispose(): Promise<void>;
}

interface CasterResource {
  draw: TerraPunctualShadowCasterDraw;
  vertex: GPUBuffer;
  index: GPUBuffer;
  uniforms: GPUBuffer[];
  bindGroups: GPUBindGroup[];
}
const CASTER_SHADER = `
struct Camera { model:mat4x4<f32>, viewProjection:mat4x4<f32> }
@group(0) @binding(0) var<uniform> camera:Camera;
struct VertexIn { @location(0) position:vec3<f32> }
@vertex fn vertexMain(input:VertexIn)->@builtin(position) vec4<f32> {
  return camera.viewProjection*camera.model*vec4<f32>(input.position,1.0);
}
`;
function releaseResources(resources: readonly CasterResource[]): void {
  for (const resource of resources) {
    try { resource.vertex.destroy(); } catch {}
    try { resource.index.destroy(); } catch {}
    for (const uniform of resource.uniforms) try { uniform.destroy(); } catch {}
  }
}

export function createViewerPunctualShadowController(ctx: ViewerPunctualShadowContext): ViewerPunctualShadowController {
  const epoch = createTerraPunctualShadowRequestEpoch();
  let frameVersion = 0;
  let pending: Promise<void> | undefined;
  let disposed = false;
  let disposal: Promise<void> | undefined;
  let resetting: Promise<void> | undefined;
  let pipeline: GPURenderPipeline | undefined;
  let pipelineDevice: GPUDevice | undefined;
  let resources: CasterResource[] = [];
  let current: ViewerPunctualShadowFrameState = {};
  const retirements = new Set<Promise<void>>();
  const nextVersion = () => frameVersion = frameVersion === 0xffff_ffff ? 1 : frameVersion + 1;
  const publish = (state: ViewerPunctualShadowFrameState) => { current = state; ctx.publish(state); };
  const retire = (device: GPUDevice, old: CasterResource[]) => {
    if (!old.length) return;
    const task = device.queue.onSubmittedWorkDone().catch(() => undefined).then(() => releaseResources(old));
    retirements.add(task);
    void task.finally(() => retirements.delete(task));
  };

  async function ensurePipeline(device: GPUDevice, isCurrent: () => boolean): Promise<boolean> {
    if (!isCurrent()) return false;
    if (pipeline && pipelineDevice === device) return true;
    const module = device.createShaderModule({ label: 'Terra viewer punctual shadow caster depth WGSL', code: CASTER_SHADER });
    const compilation = await module.getCompilationInfo();
    if (!isCurrent()) return false;
    const errors = compilation.messages.filter(message => message.type === 'error');
    if (errors.length) throw new Error('punctual shadow caster WGSL: ' + errors.map(error =>
      'line ' + error.lineNum + ':' + error.linePos + ' ' + error.message).join('\\n'));
    let candidate: GPURenderPipeline | undefined;
    let failure: unknown;
    let scopes = 0;
    try {
      device.pushErrorScope('validation'); scopes++;
      device.pushErrorScope('out-of-memory'); scopes++;
      candidate = device.createRenderPipeline({
        label: 'Terra viewer punctual shadow OPAQUE caster depth', layout: 'auto',
        vertex: { module, entryPoint: 'vertexMain', buffers: [{ arrayStride: 12,
          attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x3' }] }] },
        primitive: { topology: 'triangle-list', cullMode: 'none' },
        depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'less' },
      });
    } catch (error) { failure = error; }
    const pops: Promise<GPUError | null>[] = [];
    while (scopes-- > 0) { try { pops.push(device.popErrorScope()); } catch (error) { pops.push(Promise.reject(error)); } }
    const errorsFromScopes = (await Promise.allSettled(pops)).flatMap(item =>
      item.status === 'rejected' ? [item.reason] : item.value ? [item.value] : []);
    if (!isCurrent()) return false;
    if (failure || errorsFromScopes.length || !candidate) throw new Error('punctual shadow caster pipeline setup failed');
    if (pipelineDevice && pipelineDevice !== device) { retire(pipelineDevice, resources); resources = []; }
    pipeline = candidate; pipelineDevice = device;
    return true;
  }

  async function ensureBuffers(device: GPUDevice, frame: TerraPunctualShadowSceneFrame, isCurrent: () => boolean): Promise<boolean> {
    if (!isCurrent()) return false;
    if (!pipeline || pipelineDevice !== device) throw new Error('punctual shadow caster pipeline is unavailable');
    if (resources.length === frame.casters.length && frame.casters.every((draw, index) =>
      resources[index]!.draw.positions === draw.positions && resources[index]!.draw.indices === draw.indices)) {
      for (let i = 0; i < frame.casters.length; i++) resources[i]!.draw = frame.casters[i]!;
      return isCurrent();
    }
    const candidate: CasterResource[] = [];
    const allocated: GPUBuffer[] = [];
    let failure: unknown;
    let scopes = 0;
    try {
      device.pushErrorScope('validation'); scopes++;
      device.pushErrorScope('out-of-memory'); scopes++;
      for (const draw of frame.casters) {
        const vertex = device.createBuffer({ label: 'Terra punctual shadow caster POSITION', size: draw.positions.byteLength,
          usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST }); allocated.push(vertex);
        const index = device.createBuffer({ label: 'Terra punctual shadow caster indices', size: draw.indices.byteLength,
          usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST }); allocated.push(index);
        const vertexBytes = new Uint8Array(draw.positions.byteLength);
        vertexBytes.set(new Uint8Array(draw.positions.buffer, draw.positions.byteOffset, draw.positions.byteLength));
        device.queue.writeBuffer(vertex, 0, vertexBytes);
        const indexBytes = new Uint8Array(new ArrayBuffer(draw.indices.byteLength));
        indexBytes.set(new Uint8Array(draw.indices.buffer, draw.indices.byteOffset, draw.indices.byteLength));
        device.queue.writeBuffer(index, 0, indexBytes);
        const uniforms: GPUBuffer[] = [], bindGroups: GPUBindGroup[] = [];
        for (let face = 0; face < 6; face++) {
          const uniform = device.createBuffer({ label: 'Terra punctual caster frame matrix', size: 128,
            usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
          allocated.push(uniform); uniforms.push(uniform);
          bindGroups.push(device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: uniform } }] }));
        }
        candidate.push({ draw, vertex, index, uniforms, bindGroups });
      }
    } catch (error) { failure = error; }
    const pops: Promise<GPUError | null>[] = [];
    while (scopes-- > 0) { try { pops.push(device.popErrorScope()); } catch (error) { pops.push(Promise.reject(error)); } }
    const errors = (await Promise.allSettled(pops)).flatMap(item =>
      item.status === 'rejected' ? [item.reason] : item.value ? [item.value] : []);
    if (!isCurrent() || failure || errors.length) {
      try { await device.queue.onSubmittedWorkDone(); } catch { /* Device loss is terminal. */ }
      for (const buffer of allocated) try { buffer.destroy(); } catch {}
      if (!isCurrent()) return false;
      throw new Error('punctual shadow caster resource setup failed');
    }
    const old = resources;
    resources = candidate;
    retire(device, old);
    return true;
  }

  async function run(): Promise<void> {
    publish({});
    const initial = ctx.read();
    const { adapter, pipelines, device, sceneUniformBuffer, diffuseShUniformBuffer } = initial;
    if (!adapter || !pipelines || !device || !sceneUniformBuffer || !diffuseShUniformBuffer) return;
    const stamp = epoch.capture();
    let deviceLost = false;
    void device.lost.then(() => { deviceLost = true; }, () => { deviceLost = true; });
    const gateReason = terraPunctualViewerModeFallbackReason(initial.modes);
    const isCurrent = () => {
      const next = ctx.read();
      return !disposed && !deviceLost && epoch.isCurrent(stamp) && next.adapter === adapter && next.device === device &&
        next.pipelines === pipelines && next.sceneUniformBuffer === sceneUniformBuffer && next.diffuseShUniformBuffer === diffuseShUniformBuffer &&
        next.lightingMode === initial.lightingMode && next.sceneGeneration === initial.sceneGeneration &&
        next.requested === initial.requested && next.sourceValue === initial.sourceValue &&
        next.punctualLightEnabled === initial.punctualLightEnabled &&
        terraPunctualViewerModeFallbackReason(next.modes) === gateReason;
    };
    const version = nextVersion();
    try {
      const selectedIndex = initial.requested && !gateReason && initial.sourceValue !== '' ? Number(initial.sourceValue) : undefined;
      const source = selectedIndex === undefined ? undefined : adapter.sources.find(item => item.lightIndex === selectedIndex);
      const frame = await adapter.updateFrame({ sceneGeneration: initial.sceneGeneration, frameVersion: version,
        ...(source ? { selectedLightIndex: source.lightIndex, selectedNodeIndex: source.nodeIndex } : {}),
        ...(initial.animationTime === undefined ? {} : { timeSeconds: initial.animationTime, animationIndex: 0, loop: true }) });
      if (!isCurrent() || frame.sceneGeneration !== initial.sceneGeneration) return;
      const plan = planTerraPunctualShadowViewerFrame({ requested: initial.requested, modes: initial.modes,
        mainFrame: { lightingMode: initial.lightingMode, sceneGeneration: initial.sceneGeneration, frameVersion: version,
          lightBuffer: frame.lightBuffer, selectedNodeWorldMatrix: source ? ctx.read().getNodeWorldMatrix(source.nodeIndex) : undefined },
        shadowFrame: frame, selectedLightIndex: source?.lightIndex, selectedNodeIndex: source?.nodeIndex });
      let selected: TerraPunctualShadowViewerPipeline | undefined, sceneGroup: GPUBindGroup | undefined, receiverGroup: GPUBindGroup | undefined;
      if (plan.mode === 'selected-shadow' && plan.kind && frame.lightBuffer) {
        if (!await ensurePipeline(device, isCurrent) || !isCurrent()) return;
        if (!await ensureBuffers(device, frame, isCurrent) || !isCurrent()) return;
        selected = plan.kind === 'point' ? pipelines.point : pipelines.spot;
        if (!selected) throw new Error(pipelines.errors[plan.kind] ?? 'selected shadow pipeline is unavailable');
        selected.writeFrame(frame, 1, 0.001);
        sceneGroup = selected.createSceneGroup(sceneUniformBuffer, diffuseShUniformBuffer, frame.lightBuffer);
        receiverGroup = selected.createReceiverGroup(frame);
      }
      if (!isCurrent()) return;
      publish({ frame, plan, pipeline: selected, sceneGroup, receiverGroup });
      const ui = resolveTerraPunctualShadowViewerUiState(initial.requested, plan, adapter.sources);
      ctx.setUi(ui);
    } catch (error) {
      if (!isCurrent()) return;
      publish({});
      try { await adapter.updateFrame({ sceneGeneration: initial.sceneGeneration, frameVersion: nextVersion() }); } catch {}
      if (isCurrent()) ctx.setUi({ status: 'Fallback · ' + (error instanceof Error ? error.message : String(error)) });
    }
  }

  return {
    invalidate() { epoch.invalidate(); publish({}); },
    update() {
      if (disposed) return Promise.reject(new Error('punctual shadow controller is disposed'));
      if (resetting) return Promise.resolve();
      if (pending) { epoch.invalidate(); publish({}); return Promise.resolve(); }
      const task = run();
      pending = task;
      return task.finally(() => { if (pending === task) pending = undefined; });
    },
    encodeCasters(encoder) {
      const { frame, plan } = current;
      const device = pipelineDevice;
      if (!device || !frame || !plan || plan.mode !== 'selected-shadow' || !frame.map || !pipeline) return;
      if (frame.casters.length !== resources.length) throw new Error('punctual caster resource set is stale');
      const matrices = plan.kind === 'point' ? frame.pointFrame?.faceViewProjections : frame.spotFrame ? [frame.spotFrame.lightViewProjection] : undefined;
      const views = plan.kind === 'point' ? (frame.map.kind === 'point' ? frame.map.target.faceViews : undefined)
        : (frame.map.kind === 'spot' ? [frame.map.target.view] : undefined);
      if (!matrices || !views || views.length !== matrices.length || !views.length) throw new Error('selected punctual shadow projections are missing');
      for (let face = 0; face < views.length; face++) {
        const pass = encoder.beginRenderPass({ label: 'Terra selected ' + plan.kind + ' punctual shadow casters', colorAttachments: [],
          depthStencilAttachment: { view: views[face]!, depthClearValue: 1, depthLoadOp: 'clear', depthStoreOp: 'store' } });
        pass.setPipeline(pipeline);
        for (let index = 0; index < frame.casters.length; index++) {
          const draw = frame.casters[index]!, resource = resources[index]!;
          const uniform = new Float32Array(32); uniform.set(draw.worldMatrix, 0); uniform.set(matrices[face]!, 16);
          device.queue.writeBuffer(resource.uniforms[face]!, 0, uniform);
          pass.setBindGroup(0, resource.bindGroups[face]!); pass.setVertexBuffer(0, resource.vertex);
          pass.setIndexBuffer(resource.index, 'uint32'); pass.drawIndexed(draw.indices.length);
        }
        pass.end();
      }
    },
    reset() {
      if (disposed) return disposal ?? Promise.resolve();
      if (resetting) return resetting;
      epoch.invalidate(); publish({});
      const task = (async () => {
        try { await pending; } catch {}
        if (pipelineDevice) { try { await pipelineDevice.queue.onSubmittedWorkDone(); } catch {} }
        releaseResources(resources); resources = [];
        await Promise.allSettled([...retirements]);
      })();
      resetting = task;
      return task.finally(() => { if (resetting === task) resetting = undefined; });
    },
    dispose() {
      if (disposal) return disposal;
      disposed = true; epoch.invalidate(); publish({});
      disposal = (async () => {
        try { await resetting; } catch {}
        try { await pending; } catch {}
        if (pipelineDevice) { try { await pipelineDevice.queue.onSubmittedWorkDone(); } catch {} }
        releaseResources(resources); resources = []; pipeline = undefined; pipelineDevice = undefined;
        await Promise.allSettled([...retirements]);
      })();
      return disposal;
    },
  };
}
