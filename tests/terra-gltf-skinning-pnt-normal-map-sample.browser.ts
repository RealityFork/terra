import { parseSkinnedSceneGLB } from '../src/terra/gltf/animation/gltf-skinned-scene.ts';
import {
  buildPntNormalMapGlbSample,
} from './support/terra/fixtures/viewer-skinning-pnt-normal-map-fixture.ts';

const statusElement = document.querySelector<HTMLElement>('#status');
const detailsElement = document.querySelector<HTMLElement>('#details');
if (!statusElement || !detailsElement) throw new Error('Missing browser test status elements');

function report(message: string): void {
  detailsElement!.textContent += `${message}\n`;
}

function assert(condition: boolean, message: string): asserts condition {
  if (!condition) throw new Error(message);
}

async function run(): Promise<void> {
  const scene = parseSkinnedSceneGLB(buildPntNormalMapGlbSample());
  let resolution: Awaited<ReturnType<typeof scene.resolveTextureImages>> | undefined;
  try {
    resolution = await scene.resolveTextureImages();
    assert(resolution.images.size === 1, `Expected one decoded image, got ${resolution.images.size}`);
    assert(resolution.textures.length === 1, `Expected one texture, got ${resolution.textures.length}`);
    const bitmap = resolution.textures[0]!.image;
    assert(bitmap.width === 1 && bitmap.height === 1, `Expected a 1x1 normal map, got ${bitmap.width}x${bitmap.height}`);

    const canvas = document.createElement('canvas');
    canvas.width = 1;
    canvas.height = 1;
    const context = canvas.getContext('2d', { colorSpace: 'srgb', willReadFrequently: true });
    assert(context !== null, 'Could not create a 2D canvas for decoded texture inspection');
    context.drawImage(bitmap, 0, 0);
    const pixel = context.getImageData(0, 0, 1, 1, { colorSpace: 'srgb' }).data;
    assert(pixel[0]! >= 250, `Expected +X tangent-space red near 255, got ${pixel[0]}`);
    assert(pixel[1]! >= 120 && pixel[1]! <= 136, `Expected neutral green near 128, got ${pixel[1]}`);
    assert(pixel[2]! >= 120 && pixel[2]! <= 136, `Expected neutral blue near 128, got ${pixel[2]}`);
    assert(pixel[3] === 255, `Expected opaque normal texel, got alpha ${pixel[3]}`);

    report(`PASS: GLB embedded PNG decoded in browser to 1x1 RGBA(${pixel[0]}, ${pixel[1]}, ${pixel[2]}, ${pixel[3]}).`);
    report('PASS: texture is reachable through parsed material normalTexture → texture → image links.');
    statusElement!.dataset.result = 'pass';
    statusElement!.textContent = 'PASS — embedded normal map decoded';
  } catch (error) {
    statusElement!.dataset.result = 'fail';
    statusElement!.textContent = 'FAIL — see details';
    report(error instanceof Error ? error.stack ?? error.message : String(error));
  } finally {
    resolution?.dispose();
  }
}

void run();
