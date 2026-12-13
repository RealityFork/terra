import type { ViewerEdgeAaController } from './viewer-edge-aa-controller.ts';

export interface ViewerPostprocessFrameInput {
  readonly encoder: GPUCommandEncoder;
  readonly width: number;
  readonly height: number;
  /** Called after bloom recording, matching the viewer's current canvas acquisition order. */
  canvasView(): GPUTextureView;
  readonly toneMapPipeline: GPURenderPipeline;
  readonly toneMapBindGroup: GPUBindGroup;
  readonly bloom?: { readonly resource?: { encode(encoder: GPUCommandEncoder): void };
    readonly toneMapBindGroup?: GPUBindGroup };
  readonly edgeAa?: ViewerEdgeAaController;
  /** Optional direct-path policy for errors from the selected AA postpass only. */
  onEdgeAaError?(error: unknown): void;
}

/**
 * Records bloom, tone mapping and optional edge AA on the caller-owned encoder.
 * False means an AA target was selected but its postpass was not encoded; the
 * caller must discard this encoder. Exceptions propagate to caller policy.
 */
export function encodeViewerPostprocessFrame(input: ViewerPostprocessFrameInput): boolean {
  const { encoder } = input;
  if (input.bloom?.resource && input.bloom.toneMapBindGroup) input.bloom.resource.encode(encoder);
  const canvasView = input.canvasView();
  const edgeFrame = input.edgeAa?.beginFrame(input.width, input.height, canvasView);
  const pass = encoder.beginRenderPass({
    colorAttachments: [{
      view: edgeFrame?.toneMapTargetView ?? canvasView,
      clearValue: { r: 0, g: 0, b: 0, a: 1 },
      loadOp: 'clear', storeOp: 'store',
    }],
  });
  pass.setPipeline(input.toneMapPipeline);
  pass.setBindGroup(0, input.bloom?.toneMapBindGroup ?? input.toneMapBindGroup);
  pass.draw(3);
  pass.end();
  if (!edgeFrame?.appliesEdgeAa) return true;
  try { return edgeFrame.encodeAfterToneMap(encoder); }
  catch (error) { if (!input.onEdgeAaError) throw error; input.onEdgeAaError(error); return false; }
}
