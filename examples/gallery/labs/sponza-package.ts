import rawManifest from '../assets/manifest.json?raw';

// Only resolve the files bundled with this scene, even if a glTF URI changes.
// URL imports keep the glTF's original resource names separate from Vite's output names.
const urls = import.meta.glob<string>('../assets/sponza/*.{gltf,bin,jpg,png}', {
  eager: true, import: 'default', query: '?url&no-inline',
});
const manifest: Record<string, { bytes: number }> = JSON.parse(rawManifest);

export async function loadSponza(signal: AbortSignal, progress: (fraction: number) => void) {
  async function read(name: string) {
    const url = urls['../assets/sponza/' + name];
    const expected = manifest['sponza/' + name]?.bytes;
    if (!url || !expected || expected > 64 * 1024 ** 2) throw new Error('Unknown Sponza asset ' + name);
    const response = await fetch(url, { signal });
    if (!response.ok) throw new Error('Could not load Sponza file ' + name);
    const blob = await response.blob();
    if (blob.size !== expected) throw new Error('Incomplete Sponza file ' + name);
    return blob;
  }
  const gltfPath = 'Sponza.gltf';
  const gltf = new File([await read(gltfPath)], gltfPath, { type: 'model/gltf+json' });
  const doc: { buffers: { uri: string }[]; images: { uri: string }[] } = JSON.parse(await gltf.text());
  const paths = [...new Set([...doc.buffers, ...doc.images].map(item => item.uri))];
  const resources = new Array<{ path: string; blob: Blob }>(paths.length);
  let cursor = 0, loaded = 0;
  async function worker() {
    while (cursor < paths.length) {
      signal.throwIfAborted();
      const index = cursor++, path = paths[index];
      resources[index] = { path, blob: await read(path) };
      progress(++loaded / paths.length);
    }
  }
  await Promise.all(Array.from({ length: 6 }, worker));
  return { gltf, gltfPath, resources };
}
