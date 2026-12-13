import {
  KHR_TEXTURE_TRANSFORM,
  resolveGltfTextureTransform,
  type GltfTextureTransformDocument,
} from '../../gltf/materials/gltf-texture-transform.ts';

export class ViewerTextureCoordinateGateError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'ViewerTextureCoordinateGateError';
  }
}

type JsonObject = Record<string, unknown>;

function object(value: unknown): JsonObject | undefined {
  return value !== null && typeof value === 'object' && !Array.isArray(value)
    ? value as JsonObject
    : undefined;
}

/**
 * Fail closed when an active material TextureInfo selects anything except UV0.
 * The viewer's material shader has one packed UV stream; texture transforms only
 * alter those coordinates and do not make TEXCOORD_1 available.
 */
export function assertViewerTextureInfoUsesTexCoord0(
  document: GltfTextureTransformDocument,
  textureInfoValue: unknown,
  label: string,
): void {
  if (textureInfoValue === undefined || textureInfoValue === null) return;
  const textureInfo = object(textureInfoValue);
  if (!textureInfo) {
    throw new ViewerTextureCoordinateGateError(label + ' must be a TextureInfo object');
  }

  const rawTexCoord = textureInfo.texCoord ?? 0;
  if (!Number.isSafeInteger(rawTexCoord) || (rawTexCoord as number) < 0) {
    throw new ViewerTextureCoordinateGateError(label + '.texCoord must be a non-negative safe integer');
  }

  const extensions = object(textureInfo.extensions);
  const extensionValue = extensions?.[KHR_TEXTURE_TRANSFORM];
  let effectiveTexCoord = rawTexCoord as number;
  if (extensionValue !== undefined) {
    try {
      effectiveTexCoord = resolveGltfTextureTransform(document, textureInfoValue).texCoord;
    } catch (error) {
      throw new ViewerTextureCoordinateGateError(error instanceof Error ? error.message : String(error));
    }
  }
  if (effectiveTexCoord !== 0) {
    throw new ViewerTextureCoordinateGateError(
      label + ' uses TEXCOORD_' + effectiveTexCoord + '; only TEXCOORD_0 is supported',
    );
  }
}
