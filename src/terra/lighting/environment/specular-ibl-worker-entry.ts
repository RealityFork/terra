import {
  runSpecularIblWorkerRequest,
  type SpecularIblWorkerFailure,
  type SpecularIblWorkerRequest,
  type SpecularIblWorkerSuccess,
} from "./specular-ibl-worker.ts";

interface WorkerScope {
  onmessage: ((event: { readonly data: unknown }) => void) | null;
  postMessage(message: unknown, transfer?: Transferable[]): void;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === "object" && !Array.isArray(value);
}
function isRequest(value: unknown): value is SpecularIblWorkerRequest {
  if (!isRecord(value) || value.type !== "precompute" || !Number.isSafeInteger(value.id) ||
      !Number.isSafeInteger(value.environmentWidth) || !Number.isSafeInteger(value.environmentHeight) ||
      !(value.environmentRgb instanceof ArrayBuffer) || !isRecord(value.options)) return false;
  const o = value.options;
  return Number.isSafeInteger(o.faceSize) && Number.isSafeInteger(o.prefilterSamples) &&
    Number.isSafeInteger(o.mipCount) && Number.isSafeInteger(o.lutWidth) &&
    Number.isSafeInteger(o.lutHeight) && Number.isSafeInteger(o.lutSamples);
}
function transfers(result: SpecularIblWorkerSuccess): Transferable[] {
  const buffers = new Set<ArrayBuffer>();
  for (const level of result.prefilter.levels) {
    for (const face of level.faces) buffers.add(face.buffer as ArrayBuffer);
  }
  buffers.add(result.lut.ab.buffer as ArrayBuffer);
  return [...buffers];
}

const scope = globalThis as unknown as WorkerScope;
if (typeof document === "undefined" && typeof scope.postMessage === "function") {
  scope.onmessage = (event) => {
    const raw = event.data;
    const id = isRecord(raw) && Number.isSafeInteger(raw.id) ? raw.id as number : -1;
    try {
      if (!isRequest(raw)) throw new TypeError("Malformed specular IBL worker message.");
      const result = runSpecularIblWorkerRequest(raw);
      scope.postMessage(result, transfers(result));
    } catch (error) {
      const response: SpecularIblWorkerFailure = {
        type: "error",
        id,
        message: error instanceof Error ? error.message : String(error),
      };
      scope.postMessage(response);
    }
  };
}
