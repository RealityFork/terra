import type { ViewerPreparedDrawItem as DrawItem } from '../viewer-scene-draw-stage.ts';
import { ViewerBvhPicker } from './viewer-bvh-picker.ts';
import type { CursorRayInput } from '../../interaction/cursor-ray.ts';
import type { ViewerAlphaAwareScenePicker } from './viewer-alpha-aware-scene-picker.ts';
import { captureViewerAlphaPickRequest, isViewerAlphaPickRequestCurrent, type ViewerAlphaPickRequestStamp } from './viewer-alpha-pick-request.ts';

export interface ViewerPickingContext {
  readonly activeSceneHasSkin: boolean;
  readonly activeSceneHasMorphTargets: boolean;
  readonly viewerInverseViewProjection: Float32Array | undefined;
  readonly canvas: HTMLCanvasElement;
  readonly pickResult: HTMLPreElement;
  readonly drawItems: DrawItem[];
  readonly alphaAwarePickingToggle: HTMLInputElement;
  uploadSceneUniforms(): void;
}

export function viewerPickObjectId(item: DrawItem): string {
  return [
    item.instance.nodeIndex,
    item.primitive.meshIndex,
    item.primitive.primitiveIndex,
  ].map((value) => String(value).padStart(10, '0')).join(':');
}


export function createViewerPickingController(ctx: ViewerPickingContext, viewerBvhPicker = new ViewerBvhPicker()) {
  let alphaPickRequestSequence = 0;
  let alphaAwareScenePicker: ViewerAlphaAwareScenePicker | undefined;

  function getPointerCamera() {
    const inverseViewProjection = ctx.viewerInverseViewProjection;
    const { left, top, width, height } = ctx.canvas.getBoundingClientRect();
    if (!inverseViewProjection || width <= 0 || height <= 0) return;
    return { viewport: { x: left, y: top, width, height }, inverseViewProjection };
  }

  function pickGeometry(input: CursorRayInput, visibleItems: readonly DrawItem[]) {
    const itemsById = new Map<string, DrawItem>();
    const objects = visibleItems.map(item => {
      const id = viewerPickObjectId(item);
      itemsById.set(id, item);
      return {
        id,
        positions: item.primitive.positions,
        indices: item.primitive.indices,
        geometryKey: item.primitive,
        worldMatrix: item.instance.node.worldMatrix,
        doubleSided: item.material.doubleSided,
        frontFace: item.instance.mirrored ? 'cw' as const : 'ccw' as const,
      };
    });
    const pickOutcome = viewerBvhPicker.pick({ ...input, objects });
    if (!pickOutcome.hit) return null;
    const item = itemsById.get(pickOutcome.hit.objectId);
    if (!item) throw new Error('Picker returned an unknown viewer draw item.');
    return { item, hit: pickOutcome.hit, pickOutcome };
  }

  function pickPointerNode(input: CursorRayInput) {
    if (ctx.activeSceneHasSkin || ctx.activeSceneHasMorphTargets) return null;
    const result = pickGeometry(input, ctx.drawItems.filter(item => item.instance.visible));
    return result ? { node: result.item.instance.node, hit: { ...result.hit, nodeIndex: result.item.instance.nodeIndex } } : null;
  }

function pickCanvasPointer(event: PointerEvent): void {
  const pickRequest = ++alphaPickRequestSequence;
  if (ctx.activeSceneHasSkin || ctx.activeSceneHasMorphTargets) {
    ctx.pickResult.dataset.state = 'idle';
    ctx.pickResult.textContent = ctx.activeSceneHasMorphTargets
      ? 'CPU picking is unavailable for deformed morph geometry.'
      : 'CPU picking is unavailable for deformed skin geometry.';
    return;
  }
  ctx.uploadSceneUniforms();
  const camera = getPointerCamera();
  if (!camera) {
    ctx.pickResult.dataset.state = 'miss';
    ctx.pickResult.textContent = 'Picking is unavailable while the ctx.canvas has no valid camera viewport.';
    return;
  }

  const input = { ...camera, cursor: [event.clientX, event.clientY] as const };
  const visibleItems = ctx.drawItems.filter((item) => item.instance.visible);
  if (ctx.alphaAwarePickingToggle.checked) {
    const picker = alphaAwareScenePicker;
    if (!picker) {
      ctx.pickResult.dataset.state = 'unsupported';
      ctx.pickResult.textContent = 'Alpha-aware picking is unsupported for this scene; no geometric fallback was used.';
      return;
    }
    void runAlphaAwareViewerPick(
      picker,
      pickRequest,
      ctx.drawItems,
      input,
      visibleItems,
    );
    return;
  }
  try {
    const result = pickGeometry(input, visibleItems);
    if (!result) {
      ctx.pickResult.dataset.state = 'miss';
      ctx.pickResult.textContent = 'No mesh surface at this position.';
      return;
    }
    const { item, hit, pickOutcome } = result;
    const nodeName = item.instance.node.name.trim() || '(unnamed node)';
    const meshName = item.primitive.name?.trim() || '(unnamed mesh)';
    const alphaNote = 'Alpha coverage is ignored; this is a geometric triangle hit.';
    const accelerationNote = pickOutcome.mode === 'bvh'
      ? 'BVH accelerated.'
      : `Brute-force fallback: ${pickOutcome.fallbackReason ?? 'BVH unavailable'}.`;
    ctx.pickResult.dataset.state = 'hit';
    ctx.pickResult.textContent = [
      `Node: ${nodeName} (#${item.instance.nodeIndex})`,
      `Mesh: ${meshName} (#${item.primitive.meshIndex}), primitive #${item.primitive.primitiveIndex}, triangle #${hit.triangleIndex}`,
      `World point: (${hit.point.map((value) => value.toFixed(4)).join(', ')})`,
      `Distance: ${hit.distance.toFixed(4)} world units from the WebGPU near-plane ray origin.`,
      accelerationNote,
      alphaNote,
    ].join('\\n');
  } catch (error) {
    ctx.pickResult.dataset.state = 'error';
    ctx.pickResult.textContent = 'Picking failed: ' + (error instanceof Error ? error.message : String(error));
  }
}

async function runAlphaAwareViewerPick(
  picker: ViewerAlphaAwareScenePicker,
  pickRequest: number,
  sceneDrawItems: readonly DrawItem[],
  input: {
    readonly cursor: readonly [number, number];
    readonly viewport: { readonly x: number; readonly y: number; readonly width: number; readonly height: number };
    readonly inverseViewProjection: ArrayLike<number>;
  },
  visibleItems: readonly DrawItem[],
): Promise<void> {
  let stamp: ViewerAlphaPickRequestStamp | undefined;
  const isCurrent = (requestStamp: ViewerAlphaPickRequestStamp): boolean => {
    const currentInverseViewProjection = ctx.viewerInverseViewProjection;
    const rect = ctx.canvas.getBoundingClientRect();
    return currentInverseViewProjection !== undefined && isViewerAlphaPickRequestCurrent(requestStamp, {
      sequence: alphaPickRequestSequence,
      picker: alphaAwareScenePicker,
      sceneGeneration: picker.sceneGeneration,
      drawItems: ctx.drawItems,
      enabled: ctx.alphaAwarePickingToggle.checked,
      cursor: input.cursor,
      viewport: { x: rect.left, y: rect.top, width: rect.width, height: rect.height },
      inverseViewProjection: currentInverseViewProjection,
    });
  };
  try {
    stamp = captureViewerAlphaPickRequest({
      sequence: pickRequest,
      picker,
      sceneGeneration: picker.sceneGeneration,
      drawItems: sceneDrawItems,
      enabled: ctx.alphaAwarePickingToggle.checked,
      cursor: input.cursor,
      viewport: input.viewport,
      inverseViewProjection: input.inverseViewProjection,
    });
    const result = await picker.pick(input);
    if (!isCurrent(stamp)) return;
    if (result.state === 'unsupported') {
      ctx.pickResult.dataset.state = 'unsupported';
      ctx.pickResult.textContent = 'Alpha-aware picking unsupported; no geometric fallback was used: ' + result.reason;
      return;
    }
    if (result.state === 'miss') {
      ctx.pickResult.dataset.state = 'miss';
      ctx.pickResult.textContent = 'No alpha-visible mesh surface at this position.';
      return;
    }
    const item = visibleItems.find(candidate => viewerPickObjectId(candidate) === result.hit.instanceId);
    if (!item) {
      ctx.pickResult.dataset.state = 'unsupported';
      ctx.pickResult.textContent = 'Alpha-aware picker returned an instance outside the current visible scene; no geometric fallback was used.';
      return;
    }
    const nodeName = item.instance.node.name.trim() || '(unnamed node)';
    const meshName = item.primitive.name?.trim() || '(unnamed mesh)';
    ctx.pickResult.dataset.state = 'hit';
    ctx.pickResult.textContent = [
      `Node: ${nodeName} (#${item.instance.nodeIndex})`,
      `Mesh: ${meshName} (#${item.primitive.meshIndex}), primitive #${item.primitive.primitiveIndex}, triangle #${result.hit.triangleIndex}`,
      `World point: (${result.hit.point.map((value) => value.toFixed(4)).join(', ')})`,
      `Distance: ${result.hit.distance.toFixed(4)} world units from the WebGPU near-plane ray origin.`,
      `Alpha-aware MASK pick · sampled alpha ${result.hit.alpha.toFixed(4)} / cutoff ${result.hit.alphaCutoff.toFixed(4)}; OPAQUE remains opaque.`,
      'CPU BVH; decoded embedded texture pixels, no GPU readback.',
    ].join('\\n');
  } catch (error) {
    if (!stamp || !isCurrent(stamp)) return;
    ctx.pickResult.dataset.state = 'unsupported';
    ctx.pickResult.textContent = 'Alpha-aware picking failed; no geometric fallback was used: ' +
      (error instanceof Error ? error.message : String(error));
  }
}




  return {
    pick: pickCanvasPointer,
    getPointerCamera,
    pickPointerNode,
    invalidate() { alphaPickRequestSequence += 1; },
    clear() {
      alphaPickRequestSequence += 1;
      alphaAwareScenePicker?.dispose();
      alphaAwareScenePicker = undefined;
      viewerBvhPicker.clear();
    },
    set picker(value: ViewerAlphaAwareScenePicker | undefined) { alphaAwareScenePicker = value; },
    get picker() { return alphaAwareScenePicker; },
  };
}
