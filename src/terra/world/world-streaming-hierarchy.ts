import type { TerraWorldResourceDemand } from './world-residency.ts';

export type TerraWorldPoint = readonly [number, number, number];

export interface TerraWorldCellAddress {
  readonly level: number;
  readonly x: number;
  readonly z: number;
}

export interface TerraWorldBounds {
  readonly min: TerraWorldPoint;
  readonly max: TerraWorldPoint;
}

export interface TerraWorldNode {
  readonly address: TerraWorldCellAddress;
  readonly bounds: TerraWorldBounds;
  readonly geometricError: number;
  /** GLB representation. Empty for cells that contain only terrain. */
  readonly visual: string;
  readonly height?: string;
  readonly gi?: string;
  readonly collision?: string;
  /** Child cell keys. Omitted quadrants contain no geometry. */
  readonly children?: readonly string[];
}

export type TerraWorldCamera =
  | { readonly kind: 'perspective'; readonly position: TerraWorldPoint; readonly forward: TerraWorldPoint;
      readonly near: number; readonly fovY: number; readonly heightPx: number }
  | { readonly kind: 'orthographic'; readonly viewHeight: number; readonly heightPx: number };

export interface TerraWorldQuality {
  readonly mergePx: number;
  readonly splitPx: number;
}

export interface TerraWorldSelection {
  readonly desired: readonly TerraWorldNode[];
  /** Includes ancestors needed to keep the visual cut complete. */
  readonly demands: readonly TerraWorldResourceDemand[];
  buildRenderCut(isReady: (resourceId: string) => boolean): readonly TerraWorldNode[];
}

function validLevel(level: number): boolean {
  return Number.isSafeInteger(level) && level >= 0 && level <= 30;
}

export function terraWorldCellKey({ level, x, z }: TerraWorldCellAddress): string {
  if (!validLevel(level) || !Number.isSafeInteger(x) || !Number.isSafeInteger(z)) {
    throw new RangeError('Invalid world cell address');
  }
  return level + '/' + x + '/' + z;
}

export function terraWorldCellAddress(
  x: number, z: number, origin: readonly [number, number], baseSize: number, level = 0,
): TerraWorldCellAddress {
  const size = baseSize * 2 ** level;
  if (!validLevel(level) || !Number.isFinite(size) || size <= 0) throw new RangeError('Invalid world grid');
  const address = { level, x: Math.floor((x - origin[0]) / size), z: Math.floor((z - origin[1]) / size) };
  terraWorldCellKey(address);
  return address;
}

/** Subtract in CPU double precision before rounding for a camera-relative transform. */
export function terraWorldRelativeOrigin(origin: TerraWorldPoint, camera: TerraWorldPoint): Float32Array<ArrayBuffer> {
  return new Float32Array([origin[0] - camera[0], origin[1] - camera[1], origin[2] - camera[2]]);
}

function makeErrorProjector(camera: TerraWorldCamera): (node: TerraWorldNode) => number {
  if (!Number.isFinite(camera.heightPx) || camera.heightPx <= 0) throw new RangeError('Invalid world viewport height');
  if (camera.kind === 'orthographic') {
    if (!Number.isFinite(camera.viewHeight) || camera.viewHeight <= 0) throw new RangeError('Invalid orthographic height');
    const pixelsPerUnit = camera.heightPx / camera.viewHeight;
    return node => node.geometricError * pixelsPerUnit;
  }
  const forwardLength = Math.hypot(...camera.forward);
  if (!Number.isFinite(forwardLength) || forwardLength === 0 || !camera.position.every(Number.isFinite) ||
      !Number.isFinite(camera.near) || camera.near <= 0 ||
      !Number.isFinite(camera.fovY) || camera.fovY <= 0 || camera.fovY >= Math.PI) {
    throw new RangeError('Invalid perspective world camera');
  }
  const forward = camera.forward.map(value => value / forwardLength);
  const focalPixels = camera.heightPx / (2 * Math.tan(camera.fovY / 2));
  return node => {
    if (node.geometricError === 0) return 0;
    let nearDepth = 0;
    let farDepth = 0;
    for (const axis of [0, 1, 2] as const) {
      const a = (node.bounds.min[axis] - camera.position[axis]) * forward[axis]!;
      const b = (node.bounds.max[axis] - camera.position[axis]) * forward[axis]!;
      nearDepth += Math.min(a, b);
      farDepth += Math.max(a, b);
    }
    if (farDepth <= 0) return 0;
    return nearDepth <= camera.near ? Infinity : node.geometricError * focalPixels / nearDepth;
  };
}

/** One sparse XZ quadtree with an independent 3D bound on each cell. */
export class TerraWorldHierarchy {
  readonly #nodes = new Map<string, TerraWorldNode>();
  readonly #root: TerraWorldNode;
  #split = new Set<string>();

  constructor(nodes: readonly TerraWorldNode[], rootKey: string) {
    for (const node of nodes) {
      const key = terraWorldCellKey(node.address);
      const { min, max } = node.bounds;
      if (this.#nodes.has(key) || (!node.visual && !node.height) || !Number.isFinite(node.geometricError) || node.geometricError < 0 ||
          [...min, ...max].some(value => !Number.isFinite(value)) ||
          min.some((value, axis) => value > max[axis]!) ||
          (node.children && (node.children.length > 4 || new Set(node.children).size !== node.children.length))) {
        throw new RangeError('Invalid or duplicate world node ' + key);
      }
      this.#nodes.set(key, Object.freeze({
        address: Object.freeze({ ...node.address }),
        bounds: Object.freeze({ min: Object.freeze([...min] as [number, number, number]),
          max: Object.freeze([...max] as [number, number, number]) }),
        geometricError: node.geometricError,
        visual: node.visual,
        ...(node.height === undefined ? {} : { height: node.height }),
        gi: node.gi,
        collision: node.collision,
        children: Object.freeze([...(node.children ?? [])]),
      }));
    }
    const root = this.#nodes.get(rootKey);
    if (!root) throw new RangeError('Missing world root ' + rootKey);
    this.#root = root;
    const visited = new Set<string>();
    const validate = (node: TerraWorldNode) => {
      const key = terraWorldCellKey(node.address);
      if (visited.has(key)) throw new RangeError('World node has multiple parents ' + key);
      visited.add(key);
      for (const childKey of node.children ?? []) {
        const child = this.#nodes.get(childKey);
        if (!child || child.address.level !== node.address.level - 1 ||
            Math.floor(child.address.x / 2) !== node.address.x || Math.floor(child.address.z / 2) !== node.address.z ||
            child.bounds.min.some((value, axis) => value < node.bounds.min[axis]!) ||
            child.bounds.max.some((value, axis) => value > node.bounds.max[axis]!)) {
          throw new RangeError('Invalid world child ' + childKey + ' of ' + key);
        }
        validate(child);
      }
    };
    validate(root);
    if (visited.size !== this.#nodes.size) throw new RangeError('World hierarchy contains disconnected nodes');
  }

  /** Query a 3D region. An optional conservative intersection test can reject entire subtrees. */
  query(bounds: TerraWorldBounds, level: number, intersects?: (node: TerraWorldNode) => boolean): readonly TerraWorldNode[] {
    if (!validLevel(level) || ![...bounds.min, ...bounds.max].every(Number.isFinite) ||
        bounds.min.some((value, axis) => value > bounds.max[axis]!)) {
      throw new RangeError('Invalid world query');
    }
    const result: TerraWorldNode[] = [];
    const visit = (node: TerraWorldNode) => {
      if (node.bounds.min.some((value, axis) => value > bounds.max[axis]! ||
          node.bounds.max[axis]! < bounds.min[axis]!) || (intersects && !intersects(node))) return;
      if (node.address.level <= level || !node.children?.length) {
        result.push(node);
      } else {
        for (const key of node.children) visit(this.#nodes.get(key)!);
      }
    };
    visit(this.#root);
    return result;
  }

  select(camera: TerraWorldCamera, quality: TerraWorldQuality): TerraWorldSelection {
    return this.#select(camera, quality, true);
  }

  /** Preview a future camera without mutating the render camera's LOD hysteresis. */
  preview(camera: TerraWorldCamera, quality: TerraWorldQuality): TerraWorldSelection {
    return this.#select(camera, quality, false);
  }

  #select(camera: TerraWorldCamera, quality: TerraWorldQuality, commit: boolean): TerraWorldSelection {
    if (!Number.isFinite(quality.mergePx) || !Number.isFinite(quality.splitPx) ||
        quality.mergePx < 0 || quality.mergePx >= quality.splitPx) {
      throw new RangeError('Invalid world screen error thresholds');
    }
    const projectError = makeErrorProjector(camera);
    const previousSplit = this.#split;
    const split = new Set<string>();
    const desired: TerraWorldNode[] = [];
    const demands: TerraWorldResourceDemand[] = [];
    const nodes = this.#nodes;
    const root = this.#root;
    function visit(node: TerraWorldNode) {
      if (node.visual) demands.push(Object.freeze({ id: node.visual, priority: node.address.level }));
      const key = terraWorldCellKey(node.address);
      const error = projectError(node);
      const wantsChildren = previousSplit.has(key) ? error >= quality.mergePx : error > quality.splitPx;
      if (node.children?.length && (wantsChildren || !node.visual)) {
        split.add(key);
        for (const child of node.children) visit(nodes.get(child)!);
      } else if (node.visual) {
        desired.push(node);
      }
    }
    visit(root);
    if (commit) this.#split = split;
    return Object.freeze({
      desired: Object.freeze(desired),
      demands: Object.freeze(demands),
      buildRenderCut(isReady: (resourceId: string) => boolean) {
        const cut: TerraWorldNode[] = [];
        if (root.visual && !isReady(root.visual)) return cut;
        function ready(node: TerraWorldNode): boolean {
          if (node.visual) return isReady(node.visual);
          return (node.children ?? []).every(key => ready(nodes.get(key)!));
        }
        function draw(node: TerraWorldNode) {
          const children = node.children ?? [];
          if (!node.visual || (split.has(terraWorldCellKey(node.address)) && children.every(key => ready(nodes.get(key)!)))) {
            for (const key of children) draw(nodes.get(key)!);
          } else if (isReady(node.visual)) {
            cut.push(node);
          }
        }
        draw(root);
        return cut;
      },
    });
  }
}
