import type { V3 } from './common.ts';

export interface CityLodTile {
  readonly center: V3;
  readonly halfSize: V3;
  readonly error: number;
  readonly kind: 'mesh' | 'catalog' | 'branch';
  readonly children: readonly CityLodTile[];
  readonly state: 'idle' | 'loading' | 'ready' | 'retiring' | 'error';
}

interface CityLodCamera {
  readonly eye: V3;
  readonly view: ArrayLike<number>;
  readonly projection: ArrayLike<number>;
  readonly near: number;
  readonly height: number;
}

interface LoadGroup<T> {
  readonly priority: number;
  readonly cover: readonly T[];
  readonly pending: readonly T[];
}

export interface CityLodPlan<T extends CityLodTile> {
  readonly splits: ReadonlyMap<T, readonly T[]>;
  readonly prefetch: ReadonlyMap<T, readonly T[]>;
  readonly priority: ReadonlyMap<T, number>;
  inView(tile: T): boolean;
  replacement(tile: T, visibleOnly?: boolean): readonly T[] | null;
}

const maxFullReplacementTiles = 8;

const dot = (a: V3, b: V3) => a[0]*b[0] + a[1]*b[1] + a[2]*b[2];
const extent = (direction: V3, halfSize: V3) =>
  Math.abs(direction[0])*halfSize[0] + Math.abs(direction[1])*halfSize[1] + Math.abs(direction[2])*halfSize[2];

export function planCityLod<T extends CityLodTile>(
  root: T, camera: CityLodCamera, maxTiles: number, splitPx: number, previous: ReadonlySet<T> = new Set<T>(),
): CityLodPlan<T> {
  const splits = new Map<T, readonly T[]>();
  const prefetch = new Map<T, readonly T[]>();
  const priority = new Map<T, number>();
  const measured = new Map<T, number | undefined>();
  const visibility = new Map<T, boolean>();
  const replacements = new Map<T, readonly T[] | null>();
  const visibleReplacements = new Map<T, readonly T[] | null>();
  const matrix = camera.view;
  const right: V3 = [matrix[0]!, matrix[4]!, matrix[8]!];
  const up: V3 = [matrix[1]!, matrix[5]!, matrix[9]!];
  const forward: V3 = [-matrix[2]!, -matrix[6]!, -matrix[10]!];
  const tanX = 1 / camera.projection[0]!;
  const tanY = 1 / camera.projection[5]!;
  const focal = camera.height / (2 * tanY);
  const edgeCos = 1 / Math.hypot(1, tanX, tanY);
  const mergePx = splitPx * 0.65;
  const plane = (axis: V3, sign: number, tan: number): V3 => [
    axis[0]*sign - forward[0]*tan,
    axis[1]*sign - forward[1]*tan,
    axis[2]*sign - forward[2]*tan,
  ];
  const planes = [plane(right, 1, tanX), plane(right, -1, tanX), plane(up, 1, tanY), plane(up, -1, tanY)];

  function measure(tile: T): number | undefined {
    if (measured.has(tile)) return measured.get(tile);
    const [cx, cy, cz] = tile.center;
    const delta: V3 = [cx-camera.eye[0], cy-camera.eye[1], cz-camera.eye[2]];
    const half = tile.halfSize;
    const depth = dot(forward, delta);
    const depthExtent = extent(forward, half);
    if (depth + depthExtent < camera.near || planes.some(p => dot(p, delta) > extent(p, half))) {
      measured.set(tile, undefined);
      return undefined;
    }

    // A long, thin flying corridor or block should only be considered near where its actual box reaches the camera.
    const distance = Math.hypot(
      Math.max(0, Math.abs(delta[0])-half[0]),
      Math.max(0, Math.abs(delta[1])-half[1]),
      Math.max(0, Math.abs(delta[2])-half[2]),
    );
    const nearestDepth = Math.max(camera.near, depth-depthExtent, distance*edgeCos);
    const x = Math.max(0, Math.abs(dot(right, delta))-extent(right, half)) / tanX;
    const y = Math.max(0, Math.abs(dot(up, delta))-extent(up, half)) / tanY;
    // A facade can fill the side of the view even when the center of its bounds is behind the eye.
    const offCenter = Math.hypot(x, y) / Math.max(camera.near, depth + depthExtent);
    const error = tile.error * focal / nearestDepth;
    measured.set(tile, error);
    priority.set(tile, error / (1 + 0.38*offCenter*offCenter));
    return error;
  }

  function inView(tile: T): boolean {
    const cached = visibility.get(tile);
    if (cached !== undefined) return cached;
    // A loaded catalog has no geometry of its own. Its bounds can reach the frustum while its content is outside it.
    const visible = measure(tile) !== undefined && (
      tile.kind === 'mesh' || (tile.kind === 'catalog' && tile.state !== 'ready') ||
      (tile.children as readonly T[]).some(inView)
    );
    visibility.set(tile, visible);
    return visible;
  }

  function replacement(tile: T, visibleOnly = false): readonly T[] | null {
    const cache = visibleOnly ? visibleReplacements : replacements;
    if (cache.has(tile)) return cache.get(tile)!;
    const ceiling = tile.kind === 'mesh' ? tile.error : Infinity;
    const children = tile.children as readonly T[];

    function collect(visibleOnly: boolean) {
      const frontier: T[] = [];
      function visit(child: T): boolean {
        if (visibleOnly && !inView(child)) return true;
        if ((child.kind === 'mesh' && child.error <= ceiling) ||
            (child.kind === 'catalog' && child.state !== 'ready')) {
          frontier.push(child);
          return true;
        }
        // A nested catalog may restart at a coarser LOD. Find compatible descendants below it.
        const descendants = child.children as readonly T[];
        return descendants.length > 0 && descendants.every(visit);
      }
      return children.length && children.every(visit) ? frontier : null;
    }

    // Small splits can reserve nearby siblings. Large jumps across catalogs require only the onscreen meshes.
    const full = visibleOnly ? null : collect(false);
    const result = full && full.length <= maxFullReplacementTiles ? full :
      visibleOnly ? collect(true) : replacement(tile, true);
    cache.set(tile, result);
    return result;
  }

  const plan = { splits, prefetch, priority, inView, replacement };
  if (!inView(root)) return plan;
  const candidates = [root];
  let footprint = 1;
  const rank = (tile: T) => priority.get(tile)! * (previous.has(tile) ? 1.15 : 1);
  while (candidates.length) {
    candidates.sort((a, b) => rank(b) - rank(a));
    const tile = candidates.shift()!;
    if (tile.kind === 'mesh' && measure(tile)! <= (previous.has(tile) ? mergePx : splitPx)) continue;
    const children = replacement(tile, true);
    if (!children || footprint + children.length > maxTiles) continue;

    footprint += children.length;
    splits.set(tile, children);
    candidates.push(...children);
  }

  // Use only the remaining capacity for siblings that may be revealed by a turn.
  for (const [tile, visible] of splits) {
    const full = replacement(tile);
    if (!full || full.length <= visible.length) continue;
    const extra = full.filter(child => !visible.includes(child));
    if (footprint + extra.length > maxTiles) continue;
    footprint += extra.length;
    prefetch.set(tile, extra);
  }
  return plan;
}

export function resolveCityLod<T extends CityLodTile>(root: T, plan: CityLodPlan<T>, previous: ReadonlySet<T> = new Set<T>()) {
  const cut: T[] = [];
  const support = new Set<T>();
  const splits = new Set<T>();
  const groups: LoadGroup<T>[] = [];

  function loadGroup(owner: T, tiles: readonly T[]): LoadGroup<T> | null {
    if (tiles.some(tile => tile.state === 'error')) return null;
    const pending = tiles.filter(tile => tile.state !== 'ready');
    pending.sort((a, b) => (plan.priority.get(b) ?? 0) - (plan.priority.get(a) ?? 0));
    return pending.length ? { priority: plan.priority.get(owner) ?? 0, cover: tiles, pending } : null;
  }

  function enqueue(owner: T, tiles: readonly T[], prefetch = false) {
    const group = loadGroup(owner, tiles);
    if (group) groups.push(prefetch ? { ...group, priority: -1 } : group);
  }

  function hasCoverage(tile: T): boolean {
    if (tile.kind === 'mesh' && tile.state === 'ready') return true;
    const children = plan.splits.get(tile) ?? (previous.has(tile) ? plan.replacement(tile, true) : null);
    return children?.every(hasCoverage) ?? false;
  }

  function draw(tile: T) {
    const wanted = plan.splits.get(tile);
    const optional = plan.prefetch.get(tile);
    if (optional) {
      for (const sibling of optional) if (sibling.kind === 'mesh' && sibling.state === 'ready') support.add(sibling);
      enqueue(tile, optional, true);
    }
    const fallback = !wanted && tile.state !== 'ready' && previous.has(tile) ? plan.replacement(tile, true) : null;
    const children = wanted ?? fallback;
    if (children?.every(hasCoverage)) {
      splits.add(tile);
      for (const child of children) {
        support.add(child);
        draw(child);
      }
      if (fallback && tile.kind === 'mesh') enqueue(tile, [tile]);
      return;
    }

    if (tile.kind === 'mesh' && tile.state === 'ready') cut.push(tile);
    else if (tile.kind !== 'branch') enqueue(tile, [tile]);
    if (wanted) enqueue(tile, wanted);
  }

  if (plan.inView(root)) draw(root);
  groups.sort((a, b) => b.priority - a.priority);
  const frontier = groups.filter(group => group.priority >= 0).slice(0, 2).flatMap(group => group.cover);
  const seen = new Set<T>();
  const ahead: LoadGroup<T>[] = [];
  function lookAhead(tile: T) {
    if (seen.has(tile)) return;
    seen.add(tile);
    const children = plan.splits.get(tile);
    if (!children) return;
    const group = loadGroup(tile, children);
    if (group) ahead.push(group);
    for (const child of children) lookAhead(child);
  }
  for (const tile of frontier) lookAhead(tile);
  ahead.sort((a, b) => b.priority - a.priority);
  return { cut, support, groups, ahead, splits };
}
