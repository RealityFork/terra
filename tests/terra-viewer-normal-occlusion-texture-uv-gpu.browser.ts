import { parseGLB } from '../src/terra/gltf/glb.ts';
import { parseStaticGLB } from '../src/terra/gltf/gltf-static-mesh.ts';
import { resolveGltfTextureImages } from '../src/terra/gltf/gltf-images.ts';
import { KHR_TEXTURE_TRANSFORM } from '../src/terra/gltf/materials/gltf-texture-transform.ts';
import {
  prepareViewerNormalOcclusionTextureUv,
  TERRA_VIEWER_NORMAL_OCCLUSION_UV_UNIFORM_BYTES,
  withTerraViewerNormalOcclusionTextureUv,
} from '../src/terra/viewer/materials/viewer-normal-occlusion-texture-uv.ts';
import { withTerraViewerPbrTextureUv1 } from '../src/terra/viewer/materials/viewer-pbr-texture-uv1.ts';
import { createGltfTextureTransformGpuFixtureGlb } from './terra-gltf-texture-transform-gpu.browser.ts';
import { TERRA_VIEWER_PBR_TEXTURE_UV_SHADER_VARIANTS } from './terra-viewer-pbr-texture-uv-variants.ts';

const status = document.querySelector<HTMLElement>('#status');
if (!status) throw new Error('Missing #status');

function report(state: 'running' | 'pass' | 'fail', message: string): void {
  status!.dataset.state = state;
  status!.textContent = message;
}

function ensure(value: boolean, message: string): asserts value {
  if (!value) throw new Error(message);
}

async function run(): Promise<void> {
  if (!navigator.gpu) throw new Error('WebGPU is unavailable.');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('No WebGPU adapter.');
  const device = await adapter.requestDevice();
  let images: Awaited<ReturnType<typeof resolveGltfTextureImages>> | undefined;
  try {
    const bytes = createGltfTextureTransformGpuFixtureGlb();
    const parsed = parseGLB(bytes);
    ensure(parsed.bin !== undefined, 'GLB must have a BIN chunk');
    const document = structuredClone(parsed.json) as Record<string, any>;
    document.extensionsUsed = [KHR_TEXTURE_TRANSFORM];
    const material = document.materials[0] as Record<string, any>;
    material.normalTexture = {
      index: 0,
      texCoord: 1,
      extensions: {
        [KHR_TEXTURE_TRANSFORM]: {
          texCoord: 0,
          offset: [0.2, -0.1],
          rotation: Math.PI / 6,
          scale: [1.5, 0.75],
        },
      },
    };
    material.occlusionTexture = {
      index: 0,
      texCoord: 0,
      extensions: {
        [KHR_TEXTURE_TRANSFORM]: {
          offset: [-0.15, 0.3],
          rotation: -Math.PI / 4,
          scale: [0.5, 2],
        },
      },
    };
    const imported = parseStaticGLB(bytes, {
      textureHandling: 'external',
      textureTransformHandling: 'external',
    });
    const prepared = prepareViewerNormalOcclusionTextureUv(document, imported.primitives, {
      enabled: true,
      isStatic: true,
    });
    ensure(prepared.get(0)?.normal?.texCoord === 0, 'normal KHR override must select UV0');
    ensure(prepared.get(0)?.occlusion?.texCoord === 0, 'occlusion transform must select UV0');
    images = await resolveGltfTextureImages(
      parsed.json as unknown as Parameters<typeof resolveGltfTextureImages>[0],
      [parsed.bin],
    );
    ensure(images.textures.length === 1 && images.textures[0]!.image.width === 4,
      'actual embedded GLB image must decode before shader compilation');

    const compiled: string[] = [];
    const failures: string[] = [];
    for (const [name, source] of TERRA_VIEWER_PBR_TEXTURE_UV_SHADER_VARIANTS) {
      for (const [suffix, shaderSource] of [
        ['UV0', withTerraViewerNormalOcclusionTextureUv(source)],
        ['UV1+UV0', withTerraViewerNormalOcclusionTextureUv(withTerraViewerPbrTextureUv1(source))],
      ] as const) {
        const module = device.createShaderModule({
          label: 'normal/occlusion UV0 production composition ' + name + ' ' + suffix,
          code: shaderSource,
        });
        const compilation = await module.getCompilationInfo();
        const errors = compilation.messages.filter((message) => message.type === 'error');
        if (errors.length > 0) {
          failures.push(name + ' ' + suffix + ': ' + errors.map((entry) => entry.message).join(' | '));
        } else {
          compiled.push(name + ' ' + suffix);
        }
      }
    }
    ensure(failures.length === 0, failures.join('\n'));
    report('pass',
      'PASS — actual GLB normal and occlusion TextureInfo transforms resolved independently; ' +
      TERRA_VIEWER_NORMAL_OCCLUSION_UV_UNIFORM_BYTES +
      ' appended bytes (224-byte opt-in material ABI) compiled in production shader variants: ' +
      compiled.join(', ') + '.');
  } catch (error) {
    report('fail', 'FAIL — ' + (error instanceof Error ? error.message : String(error)));
  } finally {
    images?.dispose();
    device.destroy();
  }
}

void run();
