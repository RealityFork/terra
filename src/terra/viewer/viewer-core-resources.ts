import { createViewerPbrPipelineLayouts, type ViewerPipelineLayoutSizes, type ViewerPbrPipelineLayouts } from './viewer-pipeline-layouts.ts';
import { createTerraViewerNormalOcclusionMaterialBindGroupLayout } from './materials/viewer-material-uniform-owner.ts';
import { createTerraViewerSsaoLayouts, type TerraViewerSsaoLayouts } from '../postprocess/ssao-viewer-layouts.ts';
import { createTerraSpecularIblViewerLayouts, type TerraSpecularIblViewerLayouts } from '../lighting/environment/specular-ibl-viewer-layouts.ts';

export interface ViewerCoreResources {
  readonly sceneUniformBuffer: GPUBuffer;
  readonly shadowUniformBuffer: GPUBuffer;
  readonly diffuseShUniformBuffer: GPUBuffer;
  readonly layouts: ViewerPbrPipelineLayouts;
  readonly normalOcclusionMaterialLayout: GPUBindGroupLayout;
  readonly normalOcclusionPipelineLayout: GPUPipelineLayout;
  readonly ssaoLayouts: TerraViewerSsaoLayouts;
  readonly specularLayouts?: TerraSpecularIblViewerLayouts;
  readonly specularError?: unknown;
  readonly sceneBindGroup: GPUBindGroup;
}
export interface ViewerCoreResourcesOwner {
  /** Transfers the three buffers to the caller exactly once. */
  transfer(): ViewerCoreResources;
  /** Idempotently waits for queued writes and releases untransferred buffers. */
  dispose(): Promise<void>;
}
export type ViewerCoreResourcesResult =
  | Readonly<{ status: 'ready'; owner: ViewerCoreResourcesOwner }>
  | Readonly<{ status: 'stale' }>;

/** Owns the published device core separately from staging and from frame targets. */
export function createViewerPublishedCoreOwner() {
  let resources: ViewerCoreResources | undefined;
  function detach(): () => void {
    const previous = resources;
    resources = undefined;
    let released = false;
    return () => {
      if (released) return;
      released = true;
      if (!previous) return;
      for (const buffer of new Set([previous.sceneUniformBuffer, previous.shadowUniformBuffer, previous.diffuseShUniformBuffer])) {
        try { buffer.destroy(); } catch { /* Continue independent cleanup on device loss. */ }
      }
    };
  }
  return {
    get resources() { return resources; },
    /** Only call after retiring the previous published core. */
    install(candidate: ViewerCoreResourcesOwner): ViewerCoreResources {
      if (resources) throw new Error('Viewer core resources are already published');
      const next = candidate.transfer();
      resources = next;
      return next;
    },
    detach,
    retire(fence?: Promise<unknown>): Promise<void> {
      const release = detach();
      if (!fence) { release(); return Promise.resolve(); }
      return fence.then(release, release);
    },
  };
}

async function popScopes(device: GPUDevice, count: number): Promise<unknown[]> {
  const pops: Promise<GPUError | null>[] = [];
  while (count-- > 0) {
    try { pops.push(device.popErrorScope()); } catch (error) { pops.push(Promise.reject(error)); }
  }
  return (await Promise.allSettled(pops)).flatMap(item =>
    item.status === 'rejected' ? [item.reason] : item.value ? [item.value] : []);
}

/** Stages the viewer's core layouts and uniforms; stale candidates never transfer ownership. */
export async function createViewerCoreResources(
  device: GPUDevice,
  sizes: ViewerPipelineLayoutSizes,
  isCurrent: () => boolean,
): Promise<ViewerCoreResourcesResult> {
  const buffers: GPUBuffer[] = [];
  let state: 'staging' | 'transferred' | 'released' = 'staging';
  let disposal: Promise<void> | undefined;
  let lost = false;
  void device.lost.then(() => { lost = true; }, () => { lost = true; });
  const current = () => !lost && isCurrent();
  const dispose = (): Promise<void> => {
    if (disposal) return disposal;
    if (state === 'transferred') return Promise.resolve();
    state = 'released';
    disposal = (async () => {
      try { await device.queue.onSubmittedWorkDone(); } catch {}
      for (const buffer of buffers.splice(0)) { try { buffer.destroy(); } catch {} }
    })();
    return disposal;
  };
  if (!current()) return { status: 'stale' };
  let scopes = 0;
  try {
    device.pushErrorScope('validation'); scopes++;
    device.pushErrorScope('out-of-memory'); scopes++;
    const allocate = (label: string, size: number) => {
      const buffer = device.createBuffer({ label, size, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      buffers.push(buffer);
      return buffer;
    };
    const sceneUniformBuffer = allocate('Terra viewer scene uniforms', sizes.sceneUniformBytes);
    const shadowUniformBuffer = allocate('Terra viewer directional shadow uniforms', sizes.shadowUniformBytes);
    const shadow = new Float32Array(new ArrayBuffer(sizes.shadowUniformBytes));
    shadow.set([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1], 0);
    const inverseRootThree = 1 / Math.sqrt(3);
    shadow.set([inverseRootThree, inverseRootThree, inverseRootThree, 0], 16);
    shadow.set([4, 3.76, 3.44, 0], 20);
    device.queue.writeBuffer(shadowUniformBuffer, 0, shadow);
    const diffuseShUniformBuffer = allocate('Terra viewer diffuse environment SH uniforms', sizes.diffuseShUniformBytes);
    const layouts = createViewerPbrPipelineLayouts(device, sizes);
    const normalOcclusionMaterialLayout = createTerraViewerNormalOcclusionMaterialBindGroupLayout(device);
    const normalOcclusionPipelineLayout = device.createPipelineLayout({
      label: 'Terra viewer direct 224-byte normal/occlusion pipeline layout',
      bindGroupLayouts: [layouts.scene, normalOcclusionMaterialLayout, layouts.model],
    });
    const ssaoLayouts = createTerraViewerSsaoLayouts(device, layouts);
    const sceneBindGroup = device.createBindGroup({ layout: layouts.scene, entries: [
      { binding: 0, resource: { buffer: sceneUniformBuffer } },
      { binding: 1, resource: { buffer: diffuseShUniformBuffer } },
      { binding: 2, resource: { buffer: shadowUniformBuffer } },
    ] });
    const coreErrors = await popScopes(device, scopes); scopes = 0;
    if (!current()) { await dispose(); return { status: 'stale' }; }
    if (coreErrors.length) throw new Error('Viewer core GPU setup failed', { cause: coreErrors[0] });

    let specularLayouts: TerraSpecularIblViewerLayouts | undefined;
    let specularError: unknown;
    let optionalScopes = 0;
    try {
      device.pushErrorScope('validation'); optionalScopes++;
      device.pushErrorScope('out-of-memory'); optionalScopes++;
      specularLayouts = createTerraSpecularIblViewerLayouts(device, layouts, {
        sceneUniformBytes: sizes.sceneUniformBytes, diffuseShUniformBytes: sizes.diffuseShUniformBytes,
        shadowUniformBytes: sizes.shadowUniformBytes, controlsUniformBytes: 16,
      });
    } catch (error) { specularError = error; }
    const optionalErrors = await popScopes(device, optionalScopes);
    if (optionalErrors.length) specularError ??= optionalErrors[0];
    if (specularError) specularLayouts = undefined;
    if (!current()) { await dispose(); return { status: 'stale' }; }
    const resources: ViewerCoreResources = {
      sceneUniformBuffer, shadowUniformBuffer, diffuseShUniformBuffer, layouts,
      normalOcclusionMaterialLayout, normalOcclusionPipelineLayout, ssaoLayouts,
      specularLayouts, specularError, sceneBindGroup,
    };
    const owner: ViewerCoreResourcesOwner = {
      transfer() {
        if (state !== 'staging' || !current()) throw new Error('Viewer core resources are stale or already transferred');
        state = 'transferred';
        return resources;
      },
      dispose,
    };
    return { status: 'ready', owner };
  } catch (error) {
    if (scopes > 0) await popScopes(device, scopes);
    await dispose();
    throw error;
  }
}
