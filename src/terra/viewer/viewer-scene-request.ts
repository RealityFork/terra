import { importViewerGlb, type ViewerGlbImportOptions } from './viewer-glb-import.ts';
import { prepareViewerSceneLoad, type ViewerSceneLoadPreparationOptions } from './viewer-scene-load-preparation.ts';

export interface ViewerSceneRequestGpuContext {
  readonly device: GPUDevice;
  readonly materialLayout: GPUBindGroupLayout;
  readonly modelLayout: GPUBindGroupLayout;
}
export interface ViewerSceneRequestInput {
  readonly file: File;
  readonly prepareGlb?: (bytes: ArrayBuffer)=>Promise<ArrayBuffer>;
  readonly initialize: Promise<unknown>;
  readonly isCurrent: () => boolean;
  /** Returns undefined when the viewer/device or required layouts are unavailable. */
  readonly readGpuContext: () => ViewerSceneRequestGpuContext | undefined;
  readonly readImportOptions: (device: GPUDevice) => ViewerGlbImportOptions;
  readonly readSceneLoadOptions: (imported: Awaited<ReturnType<typeof importViewerGlb>>) => ViewerSceneLoadPreparationOptions;
}
export interface ViewerSceneRequestFactories {
  readonly importGlb: typeof importViewerGlb;
  readonly prepareScene: typeof prepareViewerSceneLoad;
}
export type ViewerSceneRequestResult =
  | Readonly<{ state: 'stale' }>
  | Readonly<{ state: 'ready'; fileBytes: ArrayBuffer; gpu: ViewerSceneRequestGpuContext;
      imported: Awaited<ReturnType<typeof importViewerGlb>>; sceneLoad: ReturnType<typeof prepareViewerSceneLoad> }>;

/** Owns decoded imported images until ready; caller owns them after the handoff. */
export async function prepareViewerSceneRequest(
  input: ViewerSceneRequestInput,
  factories: ViewerSceneRequestFactories = { importGlb: importViewerGlb, prepareScene: prepareViewerSceneLoad },
): Promise<ViewerSceneRequestResult> {
  let imported: Awaited<ReturnType<typeof importViewerGlb>> | undefined;
  let transferred = false;
  try {
    await input.initialize;
    if (!input.isCurrent()) return { state: 'stale' };
    const gpu = input.readGpuContext();
    if (!gpu) throw new Error('WebGPU renderer is not available.');
    if (!input.file.name.toLowerCase().endsWith('.glb')) {
      throw new Error('Choose a .glb file. JSON .gltf files are not supported.');
    }
    const sourceBytes = await input.file.arrayBuffer();
    if (!input.isCurrent()) return { state: 'stale' };
    const fileBytes = input.prepareGlb ? await input.prepareGlb(sourceBytes) : sourceBytes;
    const afterRead = input.readGpuContext();
    if (!input.isCurrent() || !afterRead || afterRead.device !== gpu.device ||
        afterRead.materialLayout !== gpu.materialLayout || afterRead.modelLayout !== gpu.modelLayout) return { state: 'stale' };
    imported = await factories.importGlb(fileBytes, input.readImportOptions(gpu.device));
    const afterImport = input.readGpuContext();
    if (!input.isCurrent() || !afterImport || afterImport.device !== gpu.device ||
        afterImport.materialLayout !== gpu.materialLayout || afterImport.modelLayout !== gpu.modelLayout) return { state: 'stale' };
    const sceneLoad = factories.prepareScene(input.readSceneLoadOptions(imported));
    transferred = true;
    return { state: 'ready', fileBytes, gpu, imported, sceneLoad };
  } finally {
    if (imported && !transferred) {
      try { imported.textureScene?.dispose(); } catch { /* Continue independent cleanup. */ }
      try { imported.skinnedTextureImages?.dispose(); } catch { /* Continue independent cleanup. */ }
    }
  }
}
