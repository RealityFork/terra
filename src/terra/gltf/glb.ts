/**
 * Minimal reader for the GLB 2.0 container.
 *
 * This module validates the container framing and parses its JSON chunk. It
 * does not resolve external resources or validate the glTF document schema.
 */
export type GLTFDocument = Record<string, unknown>;

export interface GLB {
  /** Parsed JSON chunk. */
  json: GLTFDocument;
  /**
   * The BIN payload, if present. This is a view into the input bytes and may
   * include up to three bytes of container padding.
   */
  bin?: Uint8Array;
}

export class GLBError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'GLBError';
  }
}

const GLB_MAGIC = 0x46546c67;
const GLB_VERSION = 2;
const JSON_CHUNK = 0x4e4f534a;
const BIN_CHUNK = 0x004e4942;
const HEADER_LENGTH = 12;
const CHUNK_HEADER_LENGTH = 8;

/**
 * Parse a GLB 2.0 byte buffer.
 *
 * Unknown chunks are skipped, as required by the GLB format. The JSON chunk
 * must be first and a BIN chunk, when present, must be second.
 */
export function parseGLB(input: ArrayBuffer | Uint8Array): GLB {
  const bytes = input instanceof Uint8Array ? input : new Uint8Array(input);

  if (bytes.byteLength < HEADER_LENGTH) {
    throw new GLBError('GLB is shorter than the 12-byte header');
  }

  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const magic = view.getUint32(0, true);
  if (magic !== GLB_MAGIC) {
    throw new GLBError('Invalid GLB magic; expected ASCII "glTF"');
  }

  const version = view.getUint32(4, true);
  if (version !== GLB_VERSION) {
    throw new GLBError(`Unsupported GLB version ${version}; expected 2`);
  }

  const declaredLength = view.getUint32(8, true);
  if (declaredLength !== bytes.byteLength) {
    throw new GLBError(
      `GLB length mismatch: header declares ${declaredLength} bytes, received ${bytes.byteLength}`,
    );
  }

  let offset = HEADER_LENGTH;
  let chunkIndex = 0;
  let json: GLTFDocument | undefined;
  let bin: Uint8Array | undefined;

  while (offset < declaredLength) {
    if (declaredLength - offset < CHUNK_HEADER_LENGTH) {
      throw new GLBError(`Truncated chunk header at byte offset ${offset}`);
    }

    const chunkLength = view.getUint32(offset, true);
    const chunkType = view.getUint32(offset + 4, true);
    const chunkDataOffset = offset + CHUNK_HEADER_LENGTH;
    const chunkEnd = chunkDataOffset + chunkLength;

    if (chunkLength % 4 !== 0) {
      throw new GLBError(`Chunk at byte offset ${offset} has a length not aligned to 4 bytes`);
    }
    if (chunkEnd > declaredLength) {
      throw new GLBError(`Chunk at byte offset ${offset} extends beyond the declared GLB length`);
    }

    if (chunkIndex === 0 && chunkType !== JSON_CHUNK) {
      throw new GLBError('The first GLB chunk must be JSON');
    }

    if (chunkType === JSON_CHUNK) {
      if (json !== undefined) {
        throw new GLBError('GLB must contain exactly one JSON chunk');
      }
      if (chunkIndex !== 0) {
        throw new GLBError('The JSON chunk must be the first GLB chunk');
      }

      let text: string;
      try {
        text = new TextDecoder('utf-8', { fatal: true }).decode(
          bytes.subarray(chunkDataOffset, chunkEnd),
        );
      } catch {
        throw new GLBError('GLB JSON chunk is not valid UTF-8');
      }

      let value: unknown;
      try {
        value = JSON.parse(text);
      } catch (error) {
        const detail = error instanceof Error ? error.message : String(error);
        throw new GLBError(`Invalid JSON in GLB JSON chunk: ${detail}`);
      }

      if (value === null || typeof value !== 'object' || Array.isArray(value)) {
        throw new GLBError('GLB JSON chunk must contain a JSON object');
      }
      json = value as GLTFDocument;
    } else if (chunkType === BIN_CHUNK) {
      if (bin !== undefined) {
        throw new GLBError('GLB may contain at most one BIN chunk');
      }
      if (chunkIndex !== 1) {
        throw new GLBError('The BIN chunk must be the second GLB chunk');
      }
      bin = bytes.subarray(chunkDataOffset, chunkEnd);
    }

    offset = chunkEnd;
    chunkIndex += 1;
  }

  if (json === undefined) {
    throw new GLBError('GLB is missing its required JSON chunk');
  }

  return bin === undefined ? { json } : { json, bin };
}

/** Allocate a bounded GLB and return the writable, unpadded BIN payload. */
export function allocateGLB(json: GLTFDocument, binaryLength: number, maxBytes: number) {
  const jsonText = JSON.stringify(json);
  if (jsonText.length > maxBytes) throw new GLBError('GLB exceeds its byte limit');
  const jsonBytes = new TextEncoder().encode(jsonText);
  const paddedJsonLength = Math.ceil(jsonBytes.byteLength / 4) * 4;
  const paddedBinLength = Math.ceil(binaryLength / 4) * 4;
  const binHeader = 20 + paddedJsonLength;
  const totalLength = binHeader + (paddedBinLength === 0 ? 0 : 8 + paddedBinLength);
  if (!Number.isSafeInteger(totalLength) || totalLength > 0xffffffff || totalLength > maxBytes) {
    throw new GLBError('GLB exceeds its byte limit');
  }
  const bytes = new Uint8Array(totalLength);
  const view = new DataView(bytes.buffer);
  view.setUint32(0, GLB_MAGIC, true);
  view.setUint32(4, GLB_VERSION, true);
  view.setUint32(8, totalLength, true);
  view.setUint32(12, paddedJsonLength, true);
  view.setUint32(16, JSON_CHUNK, true);
  bytes.fill(0x20, 20, binHeader);
  bytes.set(jsonBytes, 20);
  if (paddedBinLength > 0) {
    view.setUint32(binHeader, paddedBinLength, true);
    view.setUint32(binHeader + 4, BIN_CHUNK, true);
  }
  return { bytes, bin: bytes.subarray(binHeader + 8, binHeader + 8 + binaryLength) };
}
