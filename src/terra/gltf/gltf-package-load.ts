import {
  resolveGltfFileListPackage,
  type GltfFileListPackageOptions,
  type GltfPackageFileList,
  type ResolvedGltfFileListPackage,
} from './gltf-filelist-package.ts';

/**
 * Resolve a local package and pass its generated GLB to the existing scene
 * loader only while the owning viewer request remains current.
 */
export async function resolveGltfPackageAndLoadIfCurrent<TFile>(
  fileList: GltfPackageFileList,
  selectedGltfPath: string,
  isCurrent: () => boolean,
  createFile: (resolved: ResolvedGltfFileListPackage) => TFile,
  loadFile: (file: TFile) => void | Promise<void>,
  options: Omit<GltfFileListPackageOptions, 'selectedGltfPath'> = {},
): Promise<boolean> {
  const resolved = await resolveGltfFileListPackage(fileList, {
    ...options,
    selectedGltfPath,
  });
  if (!isCurrent()) return false;
  const file = createFile(resolved);
  if (!isCurrent()) return false;
  await loadFile(file);
  return true;
}
