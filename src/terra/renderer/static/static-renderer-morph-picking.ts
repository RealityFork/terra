import { cropGltfMorphSkinPntPickViewProjection } from '../../gltf/animation/gltf-morph-skin-pnt-gpu-picking.ts';
import { createStaticRendererGpuLifetime, type StaticRendererGpuLifetime } from './static-renderer-gpu-lifetime.ts';

const MAX_DRAWS = 16;
const READBACK_BYTES = 256 + MAX_DRAWS * 20;
const UNIFORM_BYTES = 144;
const MAX_UNIFORM_BYTES = 1024 * 1024;

export interface TerraMorphPickDraw {
  readonly objectId: number;
  readonly positions: GPUBuffer;
  readonly vertexCount: number;
  readonly gateBuffer: GPUBuffer;
  readonly index: GPUBuffer;
  readonly indexCount: number;
  readonly modelMatrix: ArrayLike<number>;
}
export type TerraMorphPickResult =
  | { readonly state: 'hit'; readonly objectId: number }
  | { readonly state: 'miss' }
  | { readonly state: 'stale' }
  | { readonly state: 'unavailable'; readonly reason: string };
export interface TerraMorphPickRequest {
  readonly viewProjection: ArrayLike<number>;
  readonly pixelX: number; readonly pixelY: number;
  readonly viewportWidth: number; readonly viewportHeight: number;
  readonly draws: readonly TerraMorphPickDraw[];
  readonly isCurrent: () => boolean;
}
export interface TerraMorphPickOwner {
  /** Encodes and submits synchronously before returning the promise. */
  pick(request: TerraMorphPickRequest): Promise<TerraMorphPickResult>;
  /** Holds GPU resources through the submitted fence or device loss. */
  dispose(): Promise<void>;
}

const SHADER = `
struct Draw { viewProjection: mat4x4<f32>, model: mat4x4<f32>, id: vec4<u32> };
@group(0) @binding(0) var<uniform> draw: Draw;
@vertex fn vs(@location(0) position: vec4<f32>) -> @invariant @builtin(position) vec4<f32> {
  let worldPosition = draw.model * vec4<f32>(position.xyz, 1.0);
  return draw.viewProjection * worldPosition;
}
@fragment fn fs() -> @location(0) u32 { return draw.id.x; }
`;

function matrix(input: ArrayLike<number>): Float32Array {
  if (!input || input.length !== 16) throw new Error('Morph pick model matrix must contain 16 finite values');
  const out = new Float32Array(16);
  for (let i = 0; i < 16; i++) {
    if (typeof input[i] !== 'number' || !Number.isFinite(input[i]!)) throw new Error('Morph pick model matrix is not finite');
    out[i] = input[i]!;
    if (!Number.isFinite(out[i])) throw new Error('Morph pick model matrix exceeds Float32 range');
  }
  if (out[3] !== 0 || out[7] !== 0 || out[11] !== 0 || out[15] !== 1) throw new Error('Morph pick model matrix must be affine');
  return out;
}

async function popScopes(device: GPUDevice, count: number): Promise<PromiseSettledResult<GPUError | null>[]> {
  const pending: Promise<GPUError | null>[] = [];
  for (let i = 0; i < count; i++) {
    try { pending.push(device.popErrorScope()); } catch (error) { pending.push(Promise.reject(error)); }
  }
  return Promise.allSettled(pending);
}
function scopeFailure(values: PromiseSettledResult<GPUError | null>[]): boolean {
  return values.some(value => value.status === 'rejected' || value.value !== null);
}

/** Fixed bounded owner: 16 draws, 576-byte staging, 1×1 ID/depth and 16 aligned uniforms. */
export async function createTerraMorphPickOwner(device: GPUDevice, lifetime?: StaticRendererGpuLifetime): Promise<TerraMorphPickOwner> {
  const alignment = device.limits.minUniformBufferOffsetAlignment;
  if (!Number.isSafeInteger(alignment) || alignment < 1) throw new Error('Invalid uniform alignment');
  const stride = Math.ceil(UNIFORM_BYTES / alignment) * alignment;
  const uniformSize = stride * MAX_DRAWS;
  if (!Number.isSafeInteger(uniformSize) || uniformSize > MAX_UNIFORM_BYTES || uniformSize > device.limits.maxBufferSize ||
      UNIFORM_BYTES > device.limits.maxUniformBufferBindingSize || READBACK_BYTES > device.limits.maxBufferSize) {
    throw new Error('Morph pick resources exceed device limits');
  }
  const gpuLifetime = lifetime ?? createStaticRendererGpuLifetime(device);
  const owned: Array<{ destroy(): void }> = [];
  let scopes = 0;
  let idTexture: GPUTexture, depthTexture: GPUTexture, staging: GPUBuffer, uniform: GPUBuffer;
  let pipeline: GPURenderPipeline, bindGroups: GPUBindGroup[];
  try {
    device.pushErrorScope('out-of-memory'); scopes++;
    device.pushErrorScope('validation'); scopes++;
    idTexture = device.createTexture({ label:'Terra morph pick ID', size:[1,1,1], format:'r32uint',
      usage:GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC }); owned.push(idTexture);
    depthTexture = device.createTexture({ label:'Terra morph pick depth', size:[1,1,1], format:'depth24plus',
      usage:GPUTextureUsage.RENDER_ATTACHMENT }); owned.push(depthTexture);
    staging = device.createBuffer({ label:'Terra morph pick readback', size:READBACK_BYTES,
      usage:GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ }); owned.push(staging);
    uniform = device.createBuffer({ label:'Terra morph pick uniforms', size:uniformSize,
      usage:GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }); owned.push(uniform);
    const shader = device.createShaderModule({ label:'Terra morph pick shader', code:SHADER });
    const layout = device.createBindGroupLayout({ entries:[{ binding:0, visibility:GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT,
      buffer:{ type:'uniform', minBindingSize:UNIFORM_BYTES } }] });
    const pipelineLayout = device.createPipelineLayout({ bindGroupLayouts:[layout] });
    pipeline = device.createRenderPipeline({
      label:'Terra committed morph pick', layout:pipelineLayout,
      vertex:{ module:shader, entryPoint:'vs', buffers:[{ arrayStride:16,
        attributes:[{ shaderLocation:0, offset:0, format:'float32x4' }] }] },
      fragment:{ module:shader, entryPoint:'fs', targets:[{ format:'r32uint' }] },
      primitive:{ topology:'triangle-list', cullMode:'none' },
      depthStencil:{ format:'depth24plus', depthWriteEnabled:true, depthCompare:'less' },
    });
    bindGroups = Array.from({ length:MAX_DRAWS }, (_, i) => device.createBindGroup({
      layout, entries:[{ binding:0, resource:{ buffer:uniform, offset:i * stride, size:UNIFORM_BYTES } }],
    }));
    const pendingScopes = popScopes(device, scopes); scopes = 0;
    const result = await gpuLifetime.raceDeviceLoss(pendingScopes).catch(() => undefined);
    if (!result || gpuLifetime.deviceLost || scopeFailure(result)) throw new Error('Morph pick GPU resource validation failed or device lost');
  } catch (error) {
    if (scopes) void popScopes(device, scopes);
    for (const resource of owned.reverse()) { try { resource.destroy(); } catch {} }
    throw error;
  }

  let closed = false, busy = false;
  let inflight: Promise<unknown> | undefined;
  let disposePromise: Promise<void> | undefined;
  const unavailable = (reason: string): TerraMorphPickResult => ({ state:'unavailable', reason });
  return {
    pick(request) {
      if (closed) return Promise.resolve(unavailable('Morph pick owner is disposed'));
      if (busy) return Promise.resolve(unavailable('Morph pick is busy'));
      let records: Array<{ draw:TerraMorphPickDraw; model:Float32Array }>, projection:Float32Array;
      try {
        if (!request || typeof request.isCurrent !== 'function' || !Array.isArray(request.draws) ||
            request.draws.length < 1 || request.draws.length > MAX_DRAWS) throw new Error('Invalid morph pick draw count');
        projection = cropGltfMorphSkinPntPickViewProjection(request.viewProjection, request.pixelX, request.pixelY,
          request.viewportWidth, request.viewportHeight);
        const ids = new Set<number>();
        records = request.draws.map(draw => {
          if (!Number.isSafeInteger(draw.objectId) || draw.objectId < 1 || draw.objectId > 0xffffffff || ids.has(draw.objectId) ||
              !Number.isSafeInteger(draw.vertexCount) || draw.vertexCount < 1 ||
              !Number.isSafeInteger(draw.indexCount) || draw.indexCount < 1 || draw.indexCount > 0xffffffff ||
              !draw.positions || draw.positions.size < draw.vertexCount * 16 || !(draw.positions.usage & GPUBufferUsage.VERTEX) ||
              !draw.index || draw.index.size < draw.indexCount * 4 || !(draw.index.usage & GPUBufferUsage.INDEX) ||
              !draw.gateBuffer || draw.gateBuffer.size < 20 ||
              !(draw.gateBuffer.usage & GPUBufferUsage.INDIRECT) || !(draw.gateBuffer.usage & GPUBufferUsage.COPY_SRC)) {
            throw new Error('Invalid morph pick draw buffers or identity');
          }
          ids.add(draw.objectId);
          // Preserve identities/counts even if the caller mutates its records while mapping.
          return { draw:{ ...draw }, model:matrix(draw.modelMatrix) };
        });
        if (!request.isCurrent()) return Promise.resolve({ state:'stale' });
      } catch (error) { return Promise.resolve(unavailable(error instanceof Error ? error.message : String(error))); }

      busy = true;
      let scopeCount = 0, submitted = false;
      let pendingScopes: Promise<PromiseSettledResult<GPUError | null>[]> | undefined;
      try {
        device.pushErrorScope('out-of-memory'); scopeCount++;
        device.pushErrorScope('validation'); scopeCount++;
        const payload = new ArrayBuffer(uniformSize);
        records.forEach(({ draw, model }, i) => {
          const offset = i * stride;
          new Float32Array(payload, offset, 16).set(projection);
          new Float32Array(payload, offset + 64, 16).set(model);
          new DataView(payload).setUint32(offset + 128, draw.objectId, true);
        });
        device.queue.writeBuffer(uniform, 0, payload);
        const encoder = device.createCommandEncoder({ label:'Terra committed morph pick' });
        const pass = encoder.beginRenderPass({ colorAttachments:[{ view:idTexture.createView(), loadOp:'clear', storeOp:'store',
          clearValue:{r:0,g:0,b:0,a:0} }], depthStencilAttachment:{ view:depthTexture.createView(),
          depthLoadOp:'clear', depthStoreOp:'store', depthClearValue:1 } });
        pass.setPipeline(pipeline);
        records.forEach(({ draw }, i) => {
          pass.setBindGroup(0, bindGroups[i]!);
          pass.setVertexBuffer(0, draw.positions);
          pass.setIndexBuffer(draw.index, 'uint32');
          pass.drawIndexedIndirect(draw.gateBuffer, 0);
        });
        pass.end();
        encoder.copyTextureToBuffer({ texture:idTexture }, { buffer:staging, bytesPerRow:256, rowsPerImage:1 },
          { width:1, height:1, depthOrArrayLayers:1 });
        records.forEach(({draw}, i) => encoder.copyBufferToBuffer(draw.gateBuffer, 0, staging, 256 + i * 20, 20));
        if (!request.isCurrent()) throw new Error('Morph pick became stale before submit');
        device.queue.submit([encoder.finish()]); submitted = true;
        pendingScopes = popScopes(device, scopeCount); scopeCount = 0;
      } catch (error) {
        if (scopeCount) void popScopes(device, scopeCount);
        busy = false;
        return Promise.resolve(unavailable(error instanceof Error ? error.message : String(error)));
      }
      if (!submitted) { busy = false; return Promise.resolve(unavailable('Morph pick was not submitted')); }
      const completion = (async (): Promise<TerraMorphPickResult> => {
        try {
          if (await gpuLifetime.waitForQueue() === 'lost') return unavailable('Device lost during morph pick');
          const checked = await gpuLifetime.raceDeviceLoss(pendingScopes!).catch(() => undefined);
          if (!checked || gpuLifetime.deviceLost || scopeFailure(checked)) return unavailable('Morph pick GPU validation failed or device lost');
          if (!request.isCurrent() || closed) return { state:'stale' };
          try {
            await gpuLifetime.raceDeviceLoss(staging.mapAsync(GPUMapMode.READ));
          } catch (error) {
            if (!gpuLifetime.deviceLost) throw error;
          }
          if (gpuLifetime.deviceLost) return unavailable('Device lost during morph pick readback');
          if (!request.isCurrent() || closed) return { state:'stale' };
          const data = new DataView(staging.getMappedRange());
          for (let i = 0; i < records.length; i++) {
            const at = 256 + i * 20, expected = records[i]!.draw.indexCount;
            if (data.getUint32(at, true) !== expected || data.getUint32(at + 4, true) !== 1 ||
                data.getUint32(at + 8, true) !== 0 || data.getUint32(at + 12, true) !== 0 ||
                data.getUint32(at + 16, true) !== 0) return unavailable('Morph pick deformation gate rejected a draw');
          }
          const id = data.getUint32(0, true);
          if (id === 0) return { state:'miss' };
          if (!records.some(record => record.draw.objectId === id)) return unavailable('Morph pick returned an unknown object ID');
          return { state:'hit', objectId:id };
        } catch (error) { return unavailable(error instanceof Error ? error.message : String(error)); }
        finally { try { staging.unmap(); } catch {} busy = false; }
      })();
      inflight = completion;
      return completion;
    },
    dispose() {
      if (!disposePromise) {
        closed = true;
        disposePromise = (async () => {
          if (inflight) await inflight;
          for (const resource of [...owned].reverse()) { try { resource.destroy(); } catch {} }
        })();
      }
      return disposePromise;
    },
  };
}
