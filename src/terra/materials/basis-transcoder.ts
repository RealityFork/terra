import { Ktx2TextureError, ktx2LevelLayout } from './ktx2.ts';
import type { BasisTextureTranscoder, Ktx2TranscodeTarget } from './ktx2.ts';

interface BasisKtx2File {
  isValid(): boolean;
  startTranscoding(): boolean;
  getImageTranscodedSizeInBytes(mip: number, layer: number, face: number, format: number): number;
  transcodeImage(
    data: Uint8Array,
    mip: number,
    layer: number,
    face: number,
    format: number,
    decodeFlags: number,
    channel0: number,
    channel1: number,
  ): boolean;
  close(): void;
  delete(): void;
}

export interface TerraBasisModule {
  initializeBasis(): void;
  readonly KTX2File: new (bytes: Uint8Array) => BasisKtx2File;
}

// Basis Universal transcoder_texture_format values. ETC1 RGB blocks can be sampled as ETC2 RGB.
const basisFormats: Record<Ktx2TranscodeTarget['codec'], number> = {
  'etc2-rgb': 0,
  'etc2-rgba': 1,
  bc1: 2,
  bc3: 3,
  bc7: 7,
  astc: 10,
  rgba8: 13,
};

/** Adapts the standalone Basis Universal module to Terra's KTX2 upload pipeline. */
export function createTerraBasisTranscoder(module: TerraBasisModule): BasisTextureTranscoder {
  module.initializeBasis();
  return async (source, target, mipCount) => {
    if (!Number.isInteger(mipCount) || mipCount < 1 || mipCount > source.levels.length) {
      throw new Ktx2TextureError('KTX2 invalid Basis transcode mip count');
    }
    const format = basisFormats[target.codec];
    const restoreEtc1sGreen = source.encoding === 'etc1s' && source.channels === 'rg';
    if (restoreEtc1sGreen && target.codec !== 'rgba8') {
      throw new Ktx2TextureError('KTX2 ETC1S red-green texture requires the RGBA8 transcode target');
    }

    try {
      const file = new module.KTX2File(source.bytes);
      try {
        if (!file.isValid() || !file.startTranscoding()) {
          throw new Ktx2TextureError('KTX2 Basis decoder rejected the texture');
        }
        return source.levels.slice(0, mipCount).map((level, mip) => {
          const { byteLength } = ktx2LevelLayout(level, target);
          if (file.getImageTranscodedSizeInBytes(mip, 0, 0, format) !== byteLength) {
            throw new Ktx2TextureError('KTX2 Basis decoder reported an invalid byte length for mip ' + mip);
          }
          const data = new Uint8Array(byteLength);
          if (!file.transcodeImage(data, mip, 0, 0, format, 0, -1, -1)) {
            throw new Ktx2TextureError('KTX2 Basis decoder failed to transcode mip ' + mip);
          }
          if (restoreEtc1sGreen) {
            // Basis decodes the second ETC1S slice into alpha.
            for (let i = 0; i < data.length; i += 4) {
              data[i + 1] = data[i + 3];
              data[i + 2] = 0;
              data[i + 3] = 255;
            }
          }
          return data;
        });
      } finally {
        try {
          file.close();
        } finally {
          file.delete();
        }
      }
    } catch (error) {
      if (error instanceof Ktx2TextureError) throw error;
      throw new Ktx2TextureError('KTX2 Basis transcode failed', { cause: error });
    }
  };
}
