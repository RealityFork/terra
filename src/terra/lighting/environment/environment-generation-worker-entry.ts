import {
  runTerraEnvironmentGenerationRequest,
  type TerraEnvironmentGenerationFailure,
  type TerraEnvironmentGenerationRequest,
  type TerraEnvironmentGenerationResult,
} from './environment-generation-core.ts';

interface WorkerScope {
  onmessage: ((event: { readonly data: unknown }) => void) | null;
  postMessage(message: unknown, transfer?: Transferable[]): void;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === 'object' && !Array.isArray(value);
}
function isRequest(value: unknown): value is TerraEnvironmentGenerationRequest {
  if (!isRecord(value) || value.type !== 'generate' ||
      !Number.isSafeInteger(value.requestId) || !Number.isSafeInteger(value.generation) ||
      !Number.isSafeInteger(value.width) || !Number.isSafeInteger(value.height) ||
      !Number.isFinite(value.yawRadians) || !(value.encodedHdr instanceof ArrayBuffer) ||
      !isRecord(value.profile)) return false;
  const p = value.profile;
  return Number.isSafeInteger(p.faceSize) && Number.isSafeInteger(p.prefilterSamples) &&
    Number.isSafeInteger(p.mipCount) && Number.isSafeInteger(p.lutWidth) &&
    Number.isSafeInteger(p.lutHeight) && Number.isSafeInteger(p.lutSamples);
}
function transfers(result: TerraEnvironmentGenerationResult): Transferable[] {
  const buffers = new Set<ArrayBuffer>();
  buffers.add(result.diffuseCoefficients.buffer as ArrayBuffer);
  for (const level of result.specular.prefilter.levels) {
    for (const face of level.faces) buffers.add(face.buffer as ArrayBuffer);
  }
  buffers.add(result.specular.lut.ab.buffer as ArrayBuffer);
  return [...buffers];
}

const scope = globalThis as unknown as WorkerScope;
if (typeof document === 'undefined' && typeof scope.postMessage === 'function') {
  scope.onmessage = (event) => {
    const raw = event.data;
    const requestId = isRecord(raw) && Number.isSafeInteger(raw.requestId) ? raw.requestId as number : -1;
    const generation = isRecord(raw) && Number.isSafeInteger(raw.generation) ? raw.generation as number : -1;
    try {
      if (!isRequest(raw)) throw new TypeError('Malformed environment-generation worker message.');
      const result = runTerraEnvironmentGenerationRequest(raw);
      scope.postMessage(result, transfers(result));
    } catch (error) {
      const response: TerraEnvironmentGenerationFailure = {
        type: 'error',
        requestId,
        generation,
        message: error instanceof Error ? error.message : String(error),
      };
      scope.postMessage(response);
    }
  };
}
