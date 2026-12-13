import * as platformPath from 'node:path';
import { lstat, mkdir } from 'node:fs/promises';

/**
 * Resolve a manifest-owned output key without permitting absolute, drive-relative,
 * UNC, or traversal paths. `pathApi` lets the regression suite exercise win32 rules on every host.
 */
export function resolveManifestKey(root, key, pathApi = platformPath) {
  if (typeof key !== 'string' || key.length === 0 || key.startsWith('/') || key.includes('\\') ||
      key.split('/').some((part) => part === '' || part === '.' || part === '..')) {
    throw new Error('Unsafe path in generated-output manifest: ' + String(key));
  }
  const rootPath = pathApi.resolve(root);
  const destination = pathApi.resolve(rootPath, ...key.split('/'));
  const relativePath = pathApi.relative(rootPath, destination);
  if (pathApi.isAbsolute(relativePath) || relativePath === '..' ||
      relativePath.startsWith('..' + pathApi.sep) || destination === rootPath) {
    throw new Error('Generated-output manifest path escapes dist: ' + key);
  }
  return destination;
}

/** Ensure the output root is a real directory, creating it only when absent. */
export async function ensureOutputRootDirectory(outputRoot) {
  let info;
  try {
    info = await lstat(outputRoot);
  } catch (error) {
    if (error?.code !== 'ENOENT') throw error;
    await mkdir(outputRoot, { recursive: true });
    info = await lstat(outputRoot);
  }
  if (info.isSymbolicLink() || !info.isDirectory()) {
    throw new Error('Package output root must be a real directory, not a symlink or non-directory: ' + outputRoot);
  }
}
