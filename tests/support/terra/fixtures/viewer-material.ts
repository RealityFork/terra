import { packViewerBaseColorUvTransform } from '../../../../src/terra/viewer/materials/viewer-base-color-uv.ts';
import { packViewerPbrTextureUvTransforms } from '../../../../src/terra/viewer/materials/viewer-pbr-texture-uv.ts';

/** Identity UVs for the base color, metallic/roughness and emissive texture slots. */
export const identityMaterialUvs = [
  ...packViewerBaseColorUvTransform(),
  ...packViewerPbrTextureUvTransforms(),
] as const;
