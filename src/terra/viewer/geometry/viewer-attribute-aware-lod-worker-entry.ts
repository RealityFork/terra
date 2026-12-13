import {
  prepareAttributeAwareLods,
  AttributeAwareLodUnsupportedTopologyError,
  type PreparedAttributeAwareLodSet,
} from '../../geometry/attribute-aware-lod-preparation.ts';
import { AttributeAwareWorkBudgetExceededError, type AttributeAwareMeshInput } from '../../geometry/mesh-simplify-attributes.ts';
import { repackAttributeAwareMultiUvLodSet } from '../../geometry/attribute-aware-multi-uv-lod.ts';
import {
  repackAttributeAwareLodSetForViewer,
  type RepackedViewerLodLevel,
} from './viewer-attribute-aware-lod-repack.ts';

interface RequestMessage {
  readonly type: 'prepare';
  readonly id: number;
  readonly positions: ArrayBuffer;
  readonly indices: ArrayBuffer;
  readonly attributes: Readonly<Record<string, ArrayBuffer>>;
  readonly targetTriangleCounts: readonly number[];
  readonly retainSourceVertexMapping?: true;
  readonly refineSurfaceError?: true;
}

interface ResultMessage {
  readonly type: 'result';
  readonly id: number;
  readonly prepared: PreparedAttributeAwareLodSet;
  readonly repacked: readonly RepackedViewerLodLevel[];
}

interface ErrorMessage {
  readonly type: 'error';
  readonly id: number;
  readonly message: string;
  readonly code?: 'unsupported-topology' | 'work-budget-exceeded';
}

interface WorkerScope {
  onmessage: ((event: { readonly data: unknown }) => void) | null;
  postMessage(message: unknown, transfer?: Transferable[]): void;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === 'object' && !Array.isArray(value);
}

const workerScope = globalThis as unknown as WorkerScope;
if (typeof document === 'undefined' && typeof workerScope.postMessage === 'function') {
  workerScope.onmessage = (event) => {
    const request = event.data as Partial<RequestMessage> | null;
    if (!request || request.type !== 'prepare' || !Number.isSafeInteger(request.id) ||
        !(request.positions instanceof ArrayBuffer) || !(request.indices instanceof ArrayBuffer) ||
        !Array.isArray(request.targetTriangleCounts) || !isRecord(request.attributes)) return;
    try {
      const attributes: Record<string, Float32Array> = {};
      for (const [semantic, buffer] of Object.entries(request.attributes)) {
        if (!(buffer instanceof ArrayBuffer)) throw new Error('worker attribute buffer is malformed');
        attributes[semantic] = new Float32Array(buffer);
      }
      const input: AttributeAwareMeshInput = {
        positions: new Float32Array(request.positions),
        indices: new Uint32Array(request.indices),
        attributes,
      };
      const prepared = prepareAttributeAwareLods(input, {
        targetTriangleCounts: request.targetTriangleCounts,
        refineSurfaceError: request.refineSurfaceError === true ? true : undefined,
        ...(request.retainSourceVertexMapping === true ? { retainSourceVertexMapping: true as const } : {}),
      });
      const repacked: readonly RepackedViewerLodLevel[] = input.attributes.TEXCOORD_1
        ? repackAttributeAwareMultiUvLodSet(prepared).map(({ levelIndex, geometry, texcoord1Stream }) =>
          Object.freeze({ ...geometry, sourceLevelIndex: levelIndex, texcoord1Stream }))
        : repackAttributeAwareLodSetForViewer(prepared);
      const response: ResultMessage = { type: 'result', id: request.id!, prepared, repacked };
      const transfer = new Set<ArrayBuffer>();
      for (const level of prepared.levels) {
        transfer.add(level.positions.buffer as ArrayBuffer);
        transfer.add(level.indices.buffer as ArrayBuffer);
        if (level.sourceVertexToOutputVertex) transfer.add(level.sourceVertexToOutputVertex.buffer as ArrayBuffer);
        for (const values of Object.values(level.attributes)) {
          transfer.add(values.buffer as ArrayBuffer);
        }
      }
      for (const level of repacked) {
        transfer.add(level.vertices.buffer as ArrayBuffer);
        transfer.add(level.indices.buffer as ArrayBuffer);
        if (level.texcoord1Stream) transfer.add(level.texcoord1Stream.buffer as ArrayBuffer);
      }
      workerScope.postMessage(response, [...transfer]);
    } catch (error) {
      const response: ErrorMessage = {
        type: 'error',
        id: request.id as number,
        message: error instanceof Error ? error.message : String(error),
        ...(error instanceof AttributeAwareLodUnsupportedTopologyError ? { code: 'unsupported-topology' as const } :
          error instanceof AttributeAwareWorkBudgetExceededError ? { code: 'work-budget-exceeded' as const } : {}),
      };
      workerScope.postMessage(response);
    }
  };
}
