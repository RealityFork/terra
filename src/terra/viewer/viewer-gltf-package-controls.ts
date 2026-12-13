import { resolveGltfPackageAndLoadIfCurrent } from '../gltf/gltf-package-load.ts';
import type { TerraMeshoptDecoderSource } from '../gltf/gltf-meshopt.ts';

export interface ViewerGltfPackageControlsContext {
  readonly input: HTMLInputElement;
  readonly scene: HTMLSelectElement;
  readonly loadButton: HTMLButtonElement;
  readonly status: HTMLSpanElement;
  readonly meshoptDecoder?: TerraMeshoptDecoderSource;
  nextRequest(): number;
  isCurrent(requestId: number): boolean;
  clearCurrentModel(): void;
  setStatus(message: string, state?: 'loading' | 'ready' | 'error'): void;
  loadGLB(file: File, requestId: number): Promise<void>;
}

function packageRelativePath(file: File): string {
  const relative = (file as File & { webkitRelativePath?: string }).webkitRelativePath;
  return typeof relative === 'string' && relative.length > 0 ? relative : file.name;
}

export function bindViewerGltfPackageControls(context: ViewerGltfPackageControlsContext): () => void {
  const { input: gltfPackageInput, scene: gltfPackageScene, loadButton: gltfPackageLoad, status: gltfPackageStatus } = context;
  function refreshGltfPackageSelection(): void {
  context.nextRequest();
  const files = Array.from(gltfPackageInput.files ?? []);
  const paths = files.map(packageRelativePath);
  const gltfPaths = paths.filter((path) => path.toLowerCase().endsWith('.gltf'));
  gltfPackageScene.replaceChildren();
  if (gltfPaths.length === 0) {
    const option = document.createElement('option');
    option.value = '';
    option.textContent = 'No .gltf file found in the selection';
    gltfPackageScene.append(option);
    gltfPackageScene.disabled = true;
    gltfPackageLoad.disabled = true;
    gltfPackageStatus.textContent = files.length === 0
      ? 'Choose a folder containing one .gltf and its referenced local files.'
      : 'The selected folder contains no .gltf file.';
    return;
  }
  if (gltfPaths.length > 1) {
    const placeholder = document.createElement('option');
    placeholder.value = '';
    placeholder.textContent = 'Select the main .gltf file';
    gltfPackageScene.append(placeholder);
  }
  for (const path of gltfPaths) {
    const option = document.createElement('option');
    option.value = path;
    option.textContent = path;
    gltfPackageScene.append(option);
  }
  gltfPackageScene.disabled = gltfPaths.length < 2;
  gltfPackageScene.value = gltfPaths.length === 1 ? gltfPaths[0]! : '';
  gltfPackageLoad.disabled = gltfPaths.length > 1;
  gltfPackageStatus.textContent = gltfPaths.length === 1
    ? `Selected ${gltfPaths[0]} with ${files.length - 1} other package file${files.length === 2 ? '' : 's'}.`
    : `Found ${gltfPaths.length} .gltf files; choose the main scene.`;
}

const onSceneChange = () => {
  context.nextRequest();
  gltfPackageLoad.disabled = gltfPackageScene.value.length === 0;
};
const onLoad = () => {
  const files = gltfPackageInput.files;
  const selectedGltfPath = gltfPackageScene.value;
  if (!files || files.length === 0 || selectedGltfPath.length === 0) return;
  const requestId = context.nextRequest();
  context.clearCurrentModel();
  context.setStatus(`Resolving local glTF package ${selectedGltfPath}…`);
  gltfPackageStatus.textContent = `Reading local resources for ${selectedGltfPath}…`;
  void (async () => {
    try {
      await resolveGltfPackageAndLoadIfCurrent(
        files,
        selectedGltfPath,
        () => context.isCurrent(requestId),
        (resolved) => {
          const buffer = resolved.glb.buffer;
          if (!(buffer instanceof ArrayBuffer) || resolved.glb.byteOffset !== 0 ||
              resolved.glb.byteLength !== buffer.byteLength) {
            throw new Error('Resolved GLB bytes must own a full-span ArrayBuffer before creating the browser File.');
          }
          const generatedName = `${selectedGltfPath.replace(/\\/g, '/')}.resolved.glb`;
          gltfPackageStatus.textContent = `Resolved ${resolved.resourceFileCount} local resources from ${resolved.gltfPath}.`;
          return new File([buffer], generatedName, { type: 'model/gltf-binary' });
        },
        (packageFile) => context.loadGLB(packageFile, requestId),
        { meshoptDecoder: context.meshoptDecoder },
      );
    } catch (error) {
      if (!context.isCurrent(requestId)) return;
      context.clearCurrentModel();
      const message = error instanceof Error ? error.message : String(error);
      gltfPackageStatus.textContent = `Package load failed: ${message}`;
      context.setStatus(`Could not load ${selectedGltfPath}: ${message}`, 'error');
    }
  })();
};

  gltfPackageInput.addEventListener('change', refreshGltfPackageSelection);
  gltfPackageScene.addEventListener('change', onSceneChange);
  gltfPackageLoad.addEventListener('click', onLoad);
  return () => {
    gltfPackageInput.removeEventListener('change', refreshGltfPackageSelection);
    gltfPackageScene.removeEventListener('change', onSceneChange);
    gltfPackageLoad.removeEventListener('click', onLoad);
  };
}
