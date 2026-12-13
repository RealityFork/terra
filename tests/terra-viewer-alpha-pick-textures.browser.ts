import { parseGLB } from '../src/terra/gltf/glb.ts';
import { parseStaticGLB } from '../src/terra/gltf/gltf-static-mesh.ts';
import { resolveGltfMaterialDescriptors } from '../src/terra/gltf/materials/gltf-materials.ts';
import { decodeViewerAlphaPickTextures } from '../src/terra/viewer/picking/viewer-alpha-pick-textures.ts';
import { evaluateViewerAlphaPickCandidate } from '../src/terra/viewer/picking/viewer-alpha-aware-picking.ts';
import { createGltfTextureTransformGpuFixtureGlb } from './terra-gltf-texture-transform-gpu.browser.ts';

export async function runViewerAlphaPickTextureDecodeBrowserTest(): Promise<string> {
  if (typeof createImageBitmap !== 'function' || typeof document === 'undefined') {
    throw new Error('Browser ImageBitmap and canvas APIs are required');
  }
  const glbBytes = createGltfTextureTransformGpuFixtureGlb();
  const parsed = parseGLB(glbBytes);
  if (!parsed.bin) throw new Error('Self-authored PNG fixture has no GLB BIN chunk');
  const primitives = parseStaticGLB(glbBytes, {
    textureHandling: 'external',
    textureTransformHandling: 'external',
  }).primitives;
  const descriptors = resolveGltfMaterialDescriptors(parsed.json, 1, {
    textureTransformHandling: 'external',
  });
  const decoded = await decodeViewerAlphaPickTextures({
    document: parsed.json,
    buffers: [parsed.bin],
    primitives,
  });
  try {
    const cpuTexture = decoded.textures.get(0);
    if (!cpuTexture) throw new Error('CPU PNG texture was not retained under original glTF texture index');
    if (cpuTexture.width !== 4 || cpuTexture.height !== 4 || cpuTexture.rgba.byteLength !== 64) {
      throw new Error('decoded PNG CPU RGBA dimensions/size are incorrect');
    }
    for (let pixel = 0; pixel < 16; pixel += 1) {
      if (cpuTexture.rgba[pixel * 4 + 3] !== 255) {
        throw new Error('fixture PNG alpha differs from the documented opaque source image');
      }
    }
    const evaluation = evaluateViewerAlphaPickCandidate({
      primitive: primitives[0]!,
      material: descriptors.materials[0]!,
      candidate: { triangleIndex: 0, barycentric: [1 / 3, 1 / 3, 1 / 3] },
      cpuTextures: decoded.textures,
    });
    if (evaluation.state !== 'hit' || evaluation.alpha !== 1) {
      throw new Error('decoded PNG pixels did not produce the expected MASK hit: ' +
        (evaluation.state === 'unsupported' ? evaluation.reason : evaluation.state));
    }
    return 'PASS: embedded PNG → createImageBitmap → temporary 2D canvas → bounded CPU RGBA → alpha MASK evaluator. ' +
      '4x4, 64 bytes, sampler=' + JSON.stringify(cpuTexture.sampler.effective) +
      '. No GPU texture upload/readback or viewer integration is exercised.';
  } finally {
    decoded.dispose();
  }
}
