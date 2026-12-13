import { parseGLB } from '../src/terra/gltf/glb.ts';
import { resolveGltfTextureImages } from '../src/terra/gltf/gltf-images.ts';
import { buildViewerPbrTextureUvFixtureGlb } from './support/terra/fixtures/viewer-pbr-texture-uv-fixture.ts';
import {
  TERRA_VIEWER_PBR_TEXTURE_UV_SHADER_VARIANTS,
  extendViewerShaderForPbrTextureUvProbe,
} from './terra-viewer-pbr-texture-uv-variants.ts';

const status = document.querySelector<HTMLElement>('#status');
if (!status) throw new Error('Missing #status');

function report(state: 'running' | 'pass' | 'fail', message: string): void {
  status!.dataset.state = state;
  status!.textContent = message;
}

async function run(): Promise<void> {
  if (!navigator.gpu) throw new Error('WebGPU is unavailable.');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('No WebGPU adapter.');
  const device = await adapter.requestDevice();
  try {
    const sample = parseGLB(buildViewerPbrTextureUvFixtureGlb());
    if (!sample.bin) throw new Error('PBR UV sample GLB has no BIN chunk');
    const decoded = await resolveGltfTextureImages(
      sample.json as unknown as Parameters<typeof resolveGltfTextureImages>[0],
      [sample.bin],
    );
    try {
      if (decoded.textures.length !== 2 || decoded.textures.some(({ image }) => image.width !== 2 || image.height !== 2)) {
        throw new Error('PBR UV sample embedded PNGs did not decode as two 2x2 images');
      }
    } finally {
      decoded.dispose();
    }
    const failures: string[] = [];
    const compiled: string[] = [];
    for (const [name, source] of TERRA_VIEWER_PBR_TEXTURE_UV_SHADER_VARIANTS) {
      const shader = device.createShaderModule({
        label: 'production 160-byte material ABI ' + name,
        code: extendViewerShaderForPbrTextureUvProbe(source),
      });
      const info = await shader.getCompilationInfo();
      const errors = info.messages.filter((message) => message.type === 'error');
      if (errors.length > 0) {
        failures.push(name + ': ' + errors.map((message) => message.message).join(' | '));
      } else {
        compiled.push(name);
      }
    }
    if (failures.length > 0) {
      throw new Error(failures.join('\n'));
    }
    report('pass',
      'PASS — sample GLB resolved two embedded 2x2 PNGs with browser createImageBitmap; actual production 160-byte MaterialUniforms WGSL compiled in every shader variant: ' +
      compiled.join(', ') + '. Each variant uses independent MR/emissive UV rows in the existing material binding.');
  } catch (error) {
    report('fail', 'FAIL — ' + (error instanceof Error ? error.message : String(error)));
  } finally {
    device.destroy();
  }
}

void run();
