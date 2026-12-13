/**
 * Adapt a browser FileList into the explicit local-resource contract used by
 * gltf-local-files.ts. This module performs no filesystem or network access.
 */
import {
  resolveLocalGltfFilesToGlb,
  type GltfLocalFilesLimits,
  type GltfLocalResourceFile,
} from './gltf-local-files.ts';

export interface GltfPackageFile extends Blob {
  readonly name: string;
  /** Browser-provided package-relative path; empty when files were selected individually. */
  readonly webkitRelativePath?: string;
}

export interface GltfPackageFileList {
  readonly length: number;
  readonly [index: number]: GltfPackageFile;
  item?(index: number): GltfPackageFile | null;
}

export interface GltfFileListPackageOptions extends Omit<GltfLocalFilesLimits, 'gltfPath'> {
  /** Select a specific package-relative .gltf when the FileList contains several. */
  selectedGltfPath?: string;
  /** Explicit relative paths indexed like the FileList; each supplied path overrides webkitRelativePath/name. */
  explicitPaths?: readonly (string | undefined)[];
}

export interface ResolvedGltfFileListPackage {
  readonly glb: Uint8Array;
  /** Effective relative path of the selected source .gltf. */
  readonly gltfPath: string;
  readonly resourceFileCount: number;
}

export class GltfFileListPackageError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'GltfFileListPackageError';
  }
}

function readFileList(fileList: GltfPackageFileList, maxResourceFiles: number): GltfPackageFile[] {
  const length = fileList?.length;
  if (typeof length !== 'number' || !Number.isSafeInteger(length) || length < 0) {
    throw new GltfFileListPackageError('fileList must have a non-negative safe length');
  }
  // One selected glTF is not counted as a resource. Check before item() calls
  // or allocating a snapshot, even for caller-provided FileList-like objects.
  if (length - 1 > maxResourceFiles) {
    throw new GltfFileListPackageError(
      `fileList contains more than maxResourceFiles + 1 (${maxResourceFiles + 1}) entries`,
    );
  }
  const files: GltfPackageFile[] = [];
  for (let index = 0; index < length; index += 1) {
    const file = typeof fileList.item === 'function' ? fileList.item(index) : fileList[index] ?? null;
    if (!(file instanceof Blob) || typeof file.name !== 'string' || file.name.length === 0) {
      throw new GltfFileListPackageError(`fileList[${index}] must be a named Blob/File`);
    }
    files.push(file);
  }
  return files;
}

function relativePathFor(file: GltfPackageFile, explicitPath: string | undefined): string {
  if (explicitPath !== undefined) return explicitPath;
  const browserPath = file.webkitRelativePath;
  return typeof browserPath === 'string' && browserPath.length > 0 ? browserPath : file.name;
}

/**
 * Select exactly one .gltf from a FileList, map every other file to its explicit
 * package path, and convert using the bounded resolver. When the picker provides
 * webkitRelativePath it takes precedence; otherwise use explicitPaths or name.
 */
export async function resolveGltfFileListPackage(
  fileList: GltfPackageFileList,
  options: GltfFileListPackageOptions = {},
): Promise<ResolvedGltfFileListPackage> {
  const maxResourceFiles = options.maxResourceFiles ?? 1024;
  if (!Number.isSafeInteger(maxResourceFiles) || maxResourceFiles <= 0) {
    throw new GltfFileListPackageError('maxResourceFiles must be a positive safe integer');
  }
  const files = readFileList(fileList, maxResourceFiles);
  if (options.explicitPaths !== undefined && options.explicitPaths.length !== files.length) {
    throw new GltfFileListPackageError('explicitPaths length must match fileList length');
  }

  const paths = files.map((file, index) => relativePathFor(file, options.explicitPaths?.[index]));
  const seen = new Set<string>();
  for (const path of paths) {
    if (seen.has(path)) throw new GltfFileListPackageError(`duplicate package path: ${path}`);
    seen.add(path);
  }

  const gltfIndices = paths.flatMap((path, index) => path.toLowerCase().endsWith('.gltf') ? [index] : []);
  if (options.selectedGltfPath !== undefined && options.selectedGltfPath.length === 0) {
    throw new GltfFileListPackageError('selectedGltfPath must be non-empty when provided');
  }
  const matchingIndices = options.selectedGltfPath === undefined
    ? gltfIndices
    : gltfIndices.filter((index) => paths[index] === options.selectedGltfPath);
  if (matchingIndices.length === 0) {
    throw new GltfFileListPackageError(options.selectedGltfPath === undefined
      ? 'FileList must contain a .gltf file'
      : `selected .gltf path was not found: ${options.selectedGltfPath}`);
  }
  if (matchingIndices.length > 1) {
    throw new GltfFileListPackageError(
      options.selectedGltfPath === undefined
        ? 'FileList contains multiple .gltf files; select one with selectedGltfPath'
        : `selected .gltf path is ambiguous: ${options.selectedGltfPath}`,
    );
  }

  const gltfIndex = matchingIndices[0]!;
  const gltfFile = files[gltfIndex]!;
  const gltfPath = paths[gltfIndex]!;
  const resourceFiles: GltfLocalResourceFile[] = files.flatMap((blob, index) =>
    index === gltfIndex ? [] : [{ path: paths[index]!, blob }]);
  const {
    selectedGltfPath: _selectedGltfPath,
    explicitPaths: _explicitPaths,
    ...limits
  } = options;
  const glb = await resolveLocalGltfFilesToGlb(gltfFile, resourceFiles, {
    ...limits,
    gltfPath,
  });
  return { glb, gltfPath, resourceFileCount: resourceFiles.length };
}
