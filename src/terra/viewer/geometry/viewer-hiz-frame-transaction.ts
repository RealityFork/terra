import type { PreparedGltfClusterScene } from '../../gltf/gltf-cluster-scene.ts';
import type { ViewerHiZGltfClusterUpdate } from './viewer-hiz-gltf-cluster-adapter.ts';
import {
  bindViewerHiZGltfClustersToDrawItems,
  type ViewerHiZClusterDrawBinding,
  type ViewerHiZViewerDrawItemLike,
} from './viewer-hiz-draw-bindings.ts';
import type { ViewerHiZStaticDepthDraw } from './viewer-hiz-depth-prepass.ts';
import type { ViewerHiZStaticFrameChain } from './viewer-hiz-static-frame-chain.ts';

export interface ViewerHiZFrameTransactionInput<TDrawItem extends ViewerHiZViewerDrawItemLike> {
  readonly device: GPUDevice;
  readonly chain: ViewerHiZStaticFrameChain;
  readonly clipFromWorld: ArrayLike<number>;
  readonly prepared: PreparedGltfClusterScene;
  readonly adapterUpdate: ViewerHiZGltfClusterUpdate;
  readonly drawItems: readonly TDrawItem[];
  readonly packedIndexBuffers: ReadonlyMap<number, GPUBuffer>;
  readonly opaqueDepthDraws: readonly ViewerHiZStaticDepthDraw[];
  /** Record all color and post-process work in this encoder; do not finish or submit it. */
  readonly recordHiZ: (
    encoder: GPUCommandEncoder,
    bindings: readonly ViewerHiZClusterDrawBinding<TDrawItem>[],
    indirectCommands: GPUBuffer,
  ) => void;
  /** Record the whole ordinary direct frame in a fresh encoder; do not finish or submit it. */
  readonly recordDirect: (encoder: GPUCommandEncoder) => void;
}

export type ViewerHiZFrameTransactionResult =
  | { readonly mode: 'hiz'; readonly commandCount: number }
  | { readonly mode: 'direct-fallback'; readonly reason: string };

export class ViewerHiZFrameTransactionError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'ViewerHiZFrameTransactionError';
  }
}

function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

function submitDirect<TDrawItem extends ViewerHiZViewerDrawItemLike>(
  input: ViewerHiZFrameTransactionInput<TDrawItem>,
  reason: string,
): ViewerHiZFrameTransactionResult {
  const encoder = input.device.createCommandEncoder({ label: 'Terra viewer direct fallback frame' });
  input.recordDirect(encoder);
  input.device.queue.submit([encoder.finish()]);
  return Object.freeze({ mode: 'direct-fallback', reason });
}

/**
 * Records a Hi-Z frame transactionally. Binding validation happens before an
 * encoder exists. If Hi-Z recording fails after depth/pyramid commands were
 * recorded, the Hi-Z encoder is abandoned, its frame slots are discarded, and
 * the direct fallback is recorded into a fresh encoder. The Hi-Z encoder is
 * never submitted on that path.
 *
 * A rejected frame.submit() is propagated rather than retried: that promise
 * represents completion after queue submission, so drawing a direct retry could
 * submit the same frame twice. The callbacks must not finish/submit encoders.
 */
export async function encodeViewerHiZFrameOrDirectFallback<TDrawItem extends ViewerHiZViewerDrawItemLike>(
  input: ViewerHiZFrameTransactionInput<TDrawItem>,
): Promise<ViewerHiZFrameTransactionResult> {
  if (!input || typeof input !== 'object' || !input.device || !input.chain ||
      typeof input.recordHiZ !== 'function' || typeof input.recordDirect !== 'function') {
    throw new ViewerHiZFrameTransactionError('device, chain, and both recording callbacks are required');
  }

  const mapping = bindViewerHiZGltfClustersToDrawItems(
    input.prepared,
    input.adapterUpdate,
    input.drawItems,
    input.packedIndexBuffers,
  );
  if (mapping.state !== 'ready') {
    return submitDirect(input, 'Hi-Z binding fallback: ' + mapping.reason);
  }

  let encoder: GPUCommandEncoder;
  try {
    encoder = input.device.createCommandEncoder({ label: 'Terra viewer Hi-Z frame' });
  } catch (error) {
    return submitDirect(input, 'Hi-Z encoder unavailable: ' + errorMessage(error));
  }

  let frame: Awaited<ReturnType<ViewerHiZStaticFrameChain['encode']>> | undefined;
  try {
    frame = input.chain.encode(encoder, input.clipFromWorld, input.opaqueDepthDraws);
    input.recordHiZ(encoder, mapping.bindings, frame.commandsBuffer);
  } catch (error) {
    if (frame) {
      try {
        await frame.discard();
      } catch (discardError) {
        throw new ViewerHiZFrameTransactionError(
          'Hi-Z recording failed (' + errorMessage(error) + ') and frame discard failed (' +
          errorMessage(discardError) + '); direct fallback was not submitted.',
        );
      }
    }
    return submitDirect(input, 'Hi-Z frame discarded; direct fallback: ' + errorMessage(error));
  }

  // Do not catch this rejection and retry: the commands may already be submitted.
  await frame.submit();
  return Object.freeze({ mode: 'hiz', commandCount: mapping.bindings.length });
}
