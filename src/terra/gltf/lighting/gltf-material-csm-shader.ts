import { withGltfUnlitViewerShader } from '../materials/gltf-unlit-viewer-shader.ts';
import { terraViewerShadowShader } from '../../viewer/materials/viewer-shader.ts';

export class GltfMaterialCsmShaderError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'GltfMaterialCsmShaderError';
  }
}

/**
 * PBR shadow receiver variant for alpha-tested MASK materials. The production
 * shadow shader already discards fragments below alphaCutoff; extend its CSM
 * direct-light branch to accepted MASK fragments as well as OPAQUE.
 */
export function withGltfPbrMaskCsmReceiver(shader: string = terraViewerShadowShader): string {
  const source = 'if (material.alpha.x < 0.5) {';
  const replacement = 'if (material.alpha.x < 1.5) {';
  if (typeof shader !== 'string' || !shader.includes(source)) {
    throw new GltfMaterialCsmShaderError('viewer shadow shader is missing its OPAQUE CSM receive branch');
  }
  if (shader.indexOf(source) !== shader.lastIndexOf(source)) {
    throw new GltfMaterialCsmShaderError('viewer shadow shader has an ambiguous OPAQUE CSM receive branch');
  }
  return shader.replace(source, replacement);
}

/** Unlit shares the exact group/vertex ABI but has no PBR or CSM receive term. */
export function createGltfUnlitCsmCompatibleShader(source: string = terraViewerShadowShader): string {
  return withGltfUnlitViewerShader(source);
}
