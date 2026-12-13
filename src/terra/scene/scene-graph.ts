import { hasFiniteMat4Values, mat4, type mat4 as Mat4 } from '../../math.ts';

/** Internal renderer access to authored components. Matrix-authored transforms keep their full affine form. */
export const nodeLocalPose = Symbol('Terra local pose');
export const nodeWorldRevision = Symbol('Terra world matrix revision');
let hierarchyRevision = 0;
export function getNodeHierarchyRevision(): number { return hierarchyRevision; }

interface LocalTransform {
  x: number; y: number; z: number; scale: number;
  qx: number; qy: number; qz: number; qw: number;
}

interface LocalPose extends LocalTransform {
  stream?: PoseStream;
  row: number;
  next?: PoseBinding;
  gpuSafe: boolean;
}

interface PoseChannel {
  set(row: number, x: number, y: number, z: number, w: number): void;
}
interface PoseStream { rotations: PoseChannel; placements: PoseChannel }
interface PoseBinding { stream: PoseStream; row: number; next?: PoseBinding }

let localRevision = 0;
export function getNodeLocalRevision(): number { return localRevision; }

// Each stream holds only numeric staging data. Keep the common case inline and allocate
// links only for nodes shared by multiple readers, each of which can use a different row.
export function bindNodePoses(poses: readonly LocalPose[], stream: PoseStream): () => void {
  for (let row = 0; row < poses.length; row++) {
    const pose = poses[row]!;
    stream.placements.set(row, pose.x, pose.y, pose.z, pose.scale);
    stream.rotations.set(row, pose.qx, pose.qy, pose.qz, pose.qw);
    if (pose.stream) pose.next = { stream: pose.stream, row: pose.row, next: pose.next };
    pose.stream = stream;
    pose.row = row;
  }
  return () => {
    for (const pose of poses) {
      if (pose.stream === stream) {
        pose.stream = pose.next?.stream;
        pose.row = pose.next?.row ?? 0;
        pose.next = pose.next?.next;
      } else {
        let link: { next?: PoseBinding } = pose;
        while (link.next && link.next.stream !== stream) link = link.next;
        if (link.next) link.next = link.next.next;
      }
    }
  };
}

function composePose(out: Mat4, pose: LocalTransform): void {
  const { x, y, z, scale, qx, qy, qz, qw } = pose;
  out[0] = (1 - 2 * (qy*qy + qz*qz)) * scale;
  out[1] = 2 * (qx*qy + qz*qw) * scale;
  out[2] = 2 * (qx*qz - qy*qw) * scale;
  out[4] = 2 * (qx*qy - qz*qw) * scale;
  out[5] = (1 - 2 * (qx*qx + qz*qz)) * scale;
  out[6] = 2 * (qy*qz + qx*qw) * scale;
  out[8] = 2 * (qx*qz + qy*qw) * scale;
  out[9] = 2 * (qy*qz - qx*qw) * scale;
  out[10] = (1 - 2 * (qx*qx + qy*qy)) * scale;
  out[3] = out[7] = out[11] = 0;
  out[12] = x; out[13] = y; out[14] = z; out[15] = 1;
}

/**
 * A small transform hierarchy for engine-owned scene objects.
 *
 * Matrices are column-major and use column vectors: a child's world matrix is
 * parent.worldMatrix * child.localMatrix. Matrix values are intentionally
 * copied at API boundaries so callers cannot bypass dirty tracking.
 *
 * This type only owns names, transforms, and parent/child relationships. It
 * does not define renderables, materials, GPU resources, or glTF semantics.
 */
export class Node {
  private _name: string;
  private readonly _localMatrix: Mat4;
  private readonly _worldMatrix: Mat4;
  private _parent: Node | null = null;
  private readonly _children: Node[] = [];
  private _worldMatrixDirty = true;
  private _pose?: LocalPose;
  private _localMatrixDirty = false;
  private _worldRevision = 0;

  constructor(name = '', localMatrix?: ArrayLike<number>) {
    this._name = name;
    this._localMatrix = mat4.create();
    this._worldMatrix = mat4.create();

    if (localMatrix !== undefined) {
      this.setLocalMatrix(localMatrix);
    }
  }

  get name(): string {
    return this._name;
  }

  set name(value: string) {
    this._name = value;
  }

  get parent(): Node | null {
    return this._parent;
  }

  /** Children in insertion order. Mutate hierarchy through add/remove. */
  get children(): readonly Node[] {
    return this._children.slice();
  }

  get worldMatrixDirty(): boolean {
    return this._worldMatrixDirty;
  }

  /** Returns a copy of the local matrix. Use setLocalMatrix to change it. */
  get localMatrix(): Mat4 {
    return this.currentLocalMatrix().slice();
  }

  /**
   * Returns a copy of the current world matrix, updating this node's
   * ancestors first when needed.
   */
  get worldMatrix(): Mat4 {
    return this.getWorldMatrix();
  }

  setLocalMatrix(matrix: ArrayLike<number>): this {
    this.copyValidatedMatrix(this._localMatrix, matrix, 'localMatrix');
    if (this._pose) hierarchyRevision++;
    this._pose = undefined;
    localRevision++;
    this._localMatrixDirty = false;
    this.markWorldMatrixDirty();
    return this;
  }

  /** Set local translation, unit rotation quaternion (xyzw) and uniform scale. */
  setLocalTRS(x: number, y: number, z: number, qx: number, qy: number, qz: number, qw: number, scale = 1): this {
    x = Math.fround(x); y = Math.fround(y); z = Math.fround(z); scale = Math.fround(scale);
    qx = Math.fround(qx); qy = Math.fround(qy); qz = Math.fround(qz); qw = Math.fround(qw);
    if (!Number.isFinite(x + y + z + scale) || !(Math.abs(qx*qx + qy*qy + qz*qz + qw*qw - 1) <= 0.00001)) {
      throw new RangeError('Local TRS requires finite values and a unit quaternion');
    }
    if (Math.abs(scale) > 1e38) {
      const probe = mat4.create();
      composePose(probe, { x, y, z, scale, qx, qy, qz, qw });
      if (!hasFiniteMat4Values(probe)) throw new RangeError('Local TRS exceeds Float32 matrix range');
    }
    const initial = !this._pose;
    if (initial) hierarchyRevision++;
    const pose = this._pose ??= { x: 0, y: 0, z: 0, scale: 1, qx: 0, qy: 0, qz: 0, qw: 1,
      stream: undefined, row: 0, next: undefined, gpuSafe: true };
    const moved = initial || pose.x !== x || pose.y !== y || pose.z !== z || pose.scale !== scale;
    const rotated = initial || pose.qx !== qx || pose.qy !== qy || pose.qz !== qz || pose.qw !== qw;
    if (!moved && !rotated) return this;
    localRevision++;
    if (moved) {
      pose.x = x; pose.y = y; pose.z = z; pose.scale = scale;
      // With at most eight ancestors these limits keep all GPU normal cofactors and world positions finite.
      const gpuSafe = scale >= 0.0625 && scale <= 16 && Math.max(Math.abs(x), Math.abs(y), Math.abs(z)) <= 1e8;
      if (gpuSafe !== pose.gpuSafe) hierarchyRevision++;
      pose.gpuSafe = gpuSafe;
    }
    if (rotated) {
      pose.qx = qx; pose.qy = qy; pose.qz = qz; pose.qw = qw;
    }
    const stream = pose.stream;
    if (stream) {
      if (rotated) stream.rotations.set(pose.row, qx, qy, qz, qw);
      if (moved) stream.placements.set(pose.row, x, y, z, scale);
      for (let link = pose.next; link; link = link.next) {
        if (rotated) link.stream.rotations.set(link.row, qx, qy, qz, qw);
        if (moved) link.stream.placements.set(link.row, x, y, z, scale);
      }
    }
    this._localMatrixDirty = true;
    this.markWorldMatrixDirty();
    return this;
  }

  get [nodeLocalPose](): Readonly<LocalPose> | undefined { return this._pose; }

  get [nodeWorldRevision](): number {
    this.updateWorldMatrix(false);
    return this._worldRevision;
  }

  private currentLocalMatrix(): Mat4 {
    if (this._localMatrixDirty) {
      composePose(this._localMatrix, this._pose!);
      this._localMatrixDirty = false;
    }
    return this._localMatrix;
  }

  /** Copies the current world matrix into out and returns out. */
  getWorldMatrix(out: Mat4 = mat4.create()): Mat4 {
    this.updateWorldMatrix(false);
    out.set(this._worldMatrix);
    return out;
  }

  /**
   * Recomputes this node's world transform if required. With recursive=true,
   * also updates all descendants. Returns this for convenient chaining.
   */
  updateWorldMatrix(recursive = true): this {
    if (this._worldMatrixDirty) {
      if (this._parent?._worldMatrixDirty) this._parent.updateWorldMatrix(false);
      this.updateWorldMatrixFromCurrentParent();
    }

    if (recursive) {
      this.updateDescendantWorldMatrices();
    }

    return this;
  }

  /**
   * Reparents child under this node. Existing parentage is removed first.
   * Throws before changing either tree if this would create a cycle.
   */
  add(child: Node): this {
    if (child === this || this.isDescendantOf(child)) {
      throw new Error('Adding this child would create a scene graph cycle');
    }

    if (child._parent === this) {
      return this;
    }

    child._parent?.remove(child);
    child._parent = this;
    hierarchyRevision++;
    this._children.push(child);
    child.markWorldMatrixDirty();
    return this;
  }

  /** Removes a direct child. Returns false when child is not attached here. */
  remove(child: Node): boolean {
    const index = this._children.indexOf(child);
    if (index < 0) {
      return false;
    }

    this._children.splice(index, 1);
    child._parent = null;
    hierarchyRevision++;
    child.markWorldMatrixDirty();
    return true;
  }

  /** Detaches this node from its parent, if it has one. */
  removeFromParent(): this {
    this._parent?.remove(this);
    return this;
  }

  private updateWorldMatrixFromCurrentParent(): void {
    if (!this._worldMatrixDirty) {
      return;
    }

    const local = this.currentLocalMatrix();
    if (this._parent === null) {
      this._worldMatrix.set(local);
    } else {
      mat4.multiply(this._worldMatrix, this._parent._worldMatrix, local);
    }

    this._worldMatrixDirty = false;
    this._worldRevision++;
  }

  private updateDescendantWorldMatrices(): void {
    for (const child of this._children) {
      child.updateWorldMatrixFromCurrentParent();
      child.updateDescendantWorldMatrices();
    }
  }

  private markWorldMatrixDirty(): void {
    // Dirtying propagates down. Reading any descendant updates its ancestors first.
    if (this._worldMatrixDirty) return;
    this._worldMatrixDirty = true;
    for (const child of this._children) {
      child.markWorldMatrixDirty();
    }
  }

  private isDescendantOf(candidate: Node): boolean {
    for (let current = this._parent; current !== null; current = current._parent) {
      if (current === candidate) {
        return true;
      }
    }
    return false;
  }

  private copyValidatedMatrix(target: Mat4, source: ArrayLike<number>, label: string): void {
    if (source.length !== 16) {
      throw new RangeError(`${label} must contain exactly 16 values`);
    }

    // An ordinary Float32 view cannot change between validation and the synchronous copy.
    // Snapshot shared views and arbitrary array-like inputs before committing any component.
    if (source instanceof Float32Array && source.buffer instanceof ArrayBuffer) {
      if (!hasFiniteMat4Values(source)) throw new TypeError(`${label} values must be finite Float32 numbers`);
      target.set(source);
      return;
    }
    const validated = new Float32Array(16);
    for (let i = 0; i < 16; i += 1) {
      const value = source[i];
      if (value === undefined || !Number.isFinite(value) || !Number.isFinite(Math.fround(value))) {
        throw new TypeError(`${label} values must be finite Float32 numbers`);
      }
      validated[i] = value;
    }

    target.set(validated);
  }
}
