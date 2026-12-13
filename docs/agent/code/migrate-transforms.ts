import type { Node } from '@realityfork/terra/render';

// Temporary bridges for matching 3D coordinate bases and identical parent chains.
// Use the source engine's public matrix API, without importing either engine in Terra.
type Target = Pick<Node, 'setLocalMatrix'>;

export function copyThreeLocal(source: {
  matrixAutoUpdate: boolean;
  updateMatrix(): void;
  matrix: { elements: ArrayLike<number> };
}, target: Target) {
  // A manually managed matrix may contain shear that recomposition would discard.
  if (source.matrixAutoUpdate) source.updateMatrix();
  target.setLocalMatrix(source.matrix.elements);
}

export function copyPixi3dLocal(source: {
  updateLocalTransform(): void;
  localTransform: { toArray(transpose: boolean): Float32Array };
}, target: Target) {
  source.updateLocalTransform();
  target.setLocalMatrix(source.localTransform.toArray(false));
}

/** Convert the clip depth of a forward-Z column-major projection or projection × view.
 * Both buffers may be the same object. Supply the actual source depth convention.
 */
export function copyForwardClip(matrix: ArrayLike<number>, depth: 'minus-one-to-one' | 'zero-to-one',
  out = new Float32Array(16)) {
  if (matrix.length !== 16 || out.length !== 16) throw new RangeError('Expected a 4x4 matrix');
  if (depth !== 'minus-one-to-one' && depth !== 'zero-to-one') throw new RangeError('Unknown depth range');
  out.set(matrix);
  if (depth === 'minus-one-to-one') {
    // z' = (z + w) / 2 before the perspective divide. Leave x, y and w unchanged.
    for (let i = 2; i < 16; i += 4) out[i] = (out[i] + out[i + 1]) * 0.5;
  }
  return out;
}
