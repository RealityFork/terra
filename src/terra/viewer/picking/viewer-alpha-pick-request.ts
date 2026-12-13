export interface ViewerAlphaPickRequestState {
  readonly sequence: number;
  readonly picker: object | undefined;
  readonly sceneGeneration: number;
  readonly drawItems: object;
  readonly enabled: boolean;
  readonly cursor: readonly [number, number];
  readonly viewport: Readonly<{ x: number; y: number; width: number; height: number }>;
  readonly inverseViewProjection: ArrayLike<number>;
}

/**
 * Immutable snapshot used to prevent an asynchronous alpha-pick completion from
 * updating the UI after its scene, mode, pointer request, viewport or camera changed.
 */
export interface ViewerAlphaPickRequestStamp {
  readonly sequence: number;
  readonly picker: object;
  readonly sceneGeneration: number;
  readonly drawItems: object;
  readonly cursor: readonly [number, number];
  readonly viewport: Readonly<{ x: number; y: number; width: number; height: number }>;
  readonly inverseViewProjection: readonly number[];
}

export function captureViewerAlphaPickRequest(
  state: ViewerAlphaPickRequestState,
): ViewerAlphaPickRequestStamp {
  if (!Number.isSafeInteger(state.sequence) || state.sequence < 0 ||
      !Number.isSafeInteger(state.sceneGeneration) || state.sceneGeneration < 0 ||
      state.picker === undefined || state.drawItems === null || typeof state.drawItems !== 'object' ||
      state.enabled !== true) {
    throw new TypeError('an active alpha-pick request requires a picker, scene, draw list and enabled mode');
  }
  if (state.inverseViewProjection === null || state.inverseViewProjection.length !== 16) {
    throw new TypeError('alpha-pick camera snapshot must contain 16 matrix values');
  }
  const matrix = Array.from({ length: 16 }, (_, index) => Number(state.inverseViewProjection[index]));
  if (matrix.some(value => !Number.isFinite(value))) {
    throw new TypeError('alpha-pick camera snapshot must contain finite matrix values');
  }
  const [cursorX, cursorY] = state.cursor;
  const { x, y, width, height } = state.viewport;
  if (![cursorX, cursorY, x, y, width, height].every(Number.isFinite) || width <= 0 || height <= 0) {
    throw new TypeError('alpha-pick cursor and viewport must be finite with positive dimensions');
  }
  return Object.freeze({
    sequence: state.sequence,
    picker: state.picker,
    sceneGeneration: state.sceneGeneration,
    drawItems: state.drawItems,
    cursor: Object.freeze([cursorX, cursorY]) as readonly [number, number],
    viewport: Object.freeze({ x, y, width, height }),
    inverseViewProjection: Object.freeze(matrix),
  });
}

/** Returns false if the UI request no longer describes the same camera/scene state. */
export function isViewerAlphaPickRequestCurrent(
  stamp: ViewerAlphaPickRequestStamp,
  current: ViewerAlphaPickRequestState,
): boolean {
  if (current.enabled !== true ||
      current.sequence !== stamp.sequence ||
      current.picker !== stamp.picker ||
      current.sceneGeneration !== stamp.sceneGeneration ||
      current.drawItems !== stamp.drawItems) return false;

  const [cursorX, cursorY] = current.cursor;
  const viewport = current.viewport;
  if (cursorX !== stamp.cursor[0] || cursorY !== stamp.cursor[1] ||
      viewport.x !== stamp.viewport.x || viewport.y !== stamp.viewport.y ||
      viewport.width !== stamp.viewport.width || viewport.height !== stamp.viewport.height) return false;

  const matrix = current.inverseViewProjection;
  if (matrix === null || matrix.length !== 16) return false;
  for (let index = 0; index < 16; index += 1) {
    const value = Number(matrix[index]);
    if (!Number.isFinite(value) || value !== stamp.inverseViewProjection[index]) return false;
  }
  return true;
}
