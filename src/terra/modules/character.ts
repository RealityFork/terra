import type { FrameContext, Module, ModuleHandle } from '../runtime/types.ts';
import type { TerraWorldBounds, TerraWorldPoint } from '../world/world-streaming-hierarchy.ts';
import { capsuleSweepBounds, validateCapsuleSweep, type TerraCapsuleCollision,
  type TerraCapsuleContact, type TerraCapsuleSweep } from './capsule-collision.ts';
import type { StreamingSource } from './world.ts';

export interface TerraCharacterOptions {
  readonly collision: TerraCapsuleCollision;
  /** Spawn at a non-intersecting feet position. World up is +Y. */
  readonly feet: TerraWorldPoint;
  readonly radius?: number;
  readonly height?: number;
  readonly walkSpeed?: number;
  readonly jumpSpeed?: number;
  readonly gravity?: number;
  readonly maxFallSpeed?: number;
  readonly maxSlopeRadians?: number;
  readonly stepHeight?: number;
  readonly groundSnapDistance?: number;
  readonly skinDistance?: number;
}

export interface TerraCharacterInput {
  /** World-space XZ movement intent. Vectors longer than one are normalized. */
  readonly movement: readonly [x: number, z: number];
  /** One jump press. Supply an edge-triggered input from the application. */
  readonly jump?: boolean;
}

export interface TerraCharacterState {
  readonly feet: TerraWorldPoint;
  readonly grounded: boolean;
  readonly verticalVelocity: number;
  readonly waitingForCollision: boolean;
  readonly missingRegions: readonly string[];
}

export interface TerraCharacterController {
  readonly state: TerraCharacterState;
  step(fixedDt: number, input: TerraCharacterInput): TerraCharacterState;
  /** Collision demand around the current capsule, including any blocked sweep. */
  streamingSource(id: string, options?: { readonly padding?: number; readonly priority?: number }): StreamingSource;
}

const STILL: TerraWorldPoint = [0, 0, 0];
const NO_MISSING: readonly string[] = Object.freeze([]);
const EPSILON = 1e-8;
const COLLISION_ONLY = Object.freeze(['collision'] as const);

function finiteAtLeast(value: number, minimum: number, name: string): number {
  if (!Number.isFinite(value) || value < minimum) throw new RangeError('Invalid character ' + name);
  return value;
}

const dot = (a: TerraWorldPoint, b: TerraWorldPoint): number => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const addScaled = (a: TerraWorldPoint, b: TerraWorldPoint, scale: number): TerraWorldPoint =>
  [a[0] + b[0] * scale, a[1] + b[1] * scale, a[2] + b[2] * scale];
const cross = (a: TerraWorldPoint, b: TerraWorldPoint): TerraWorldPoint =>
  [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];

function clipAlongContacts(remaining: TerraWorldPoint, contact: TerraWorldPoint, planes: readonly TerraWorldPoint[]) {
  const clipped = addScaled(remaining, contact, -Math.min(0, dot(remaining, contact)));
  const conflicting = planes.find(plane => dot(plane, clipped) < -EPSILON);
  if (!conflicting) return clipped;

  // Two blocking planes leave only their line of intersection as a valid direction.
  const crease = cross(contact, conflicting);
  const lengthSquared = dot(crease, crease);
  if (lengthSquared < EPSILON) return STILL;
  const alongCrease = addScaled(STILL, crease, dot(remaining, crease) / lengthSquared);
  return planes.every(plane => dot(plane, alongCrease) >= -EPSILON) ? alongCrease : STILL;
}

function flatNormal(hit: TerraCapsuleContact): TerraWorldPoint {
  const { normal, surfaceNormal } = hit;
  const flat = Math.hypot(normal[0], normal[2]);
  if (flat > EPSILON) return [normal[0] / flat, 0, normal[2] / flat];
  const surface = Math.hypot(surfaceNormal[0], surfaceNormal[2]);
  return surface > EPSILON ? [surfaceNormal[0] / surface, 0, surfaceNormal[2] / surface] : normal;
}

function unionBounds(a: TerraWorldBounds, b: TerraWorldBounds): TerraWorldBounds {
  return {
    min: [Math.min(a.min[0], b.min[0]), Math.min(a.min[1], b.min[1]), Math.min(a.min[2], b.min[2])],
    max: [Math.max(a.max[0], b.max[0]), Math.max(a.max[1], b.max[1]), Math.max(a.max[2], b.max[2])],
  };
}

/** Owns one kinematic character pose and works with static or streamed capsule queries. */
export function createTerraCharacterController(options: TerraCharacterOptions): TerraCharacterController {
  const { collision, radius = .32, height = 1.8 } = options;
  const walkSpeed = finiteAtLeast(options.walkSpeed ?? 5, 0, 'walkSpeed');
  const jumpSpeed = finiteAtLeast(options.jumpSpeed ?? 5, 0, 'jumpSpeed');
  const gravity = finiteAtLeast(options.gravity ?? 18, 0, 'gravity');
  const maxFallSpeed = finiteAtLeast(options.maxFallSpeed ?? 35, 0, 'maxFallSpeed');
  const stepHeight = finiteAtLeast(options.stepHeight ?? .3, 0, 'stepHeight');
  const snapDistance = finiteAtLeast(options.groundSnapDistance ?? .16, 0, 'groundSnapDistance');
  const skin = finiteAtLeast(options.skinDistance ?? Math.min(.005, radius * .02), 0, 'skinDistance');
  const slope = finiteAtLeast(options.maxSlopeRadians ?? Math.PI / 4, 0, 'maxSlopeRadians');
  if (slope >= Math.PI / 2 || typeof collision.sweepCapsule !== 'function') throw new RangeError('Invalid character slope or collision source');
  const slopeCosine = Math.cos(slope);
  const shape = (feet: TerraWorldPoint, delta: TerraWorldPoint): TerraCapsuleSweep => ({ feet, radius, height, delta });
  validateCapsuleSweep(shape(options.feet, STILL));

  let state: TerraCharacterState = Object.freeze({
    feet: Object.freeze([...options.feet] as [number, number, number]), grounded: false, verticalVelocity: 0,
    waitingForCollision: false, missingRegions: NO_MISSING,
  });
  let pendingSweep: TerraWorldBounds | undefined;
  let pendingJump = false;
  let hasSimulated = false;

  const isWalkable = (hit: TerraCapsuleContact) =>
    hit.normal[1] >= slopeCosine - EPSILON && hit.surfaceNormal[1] >= slopeCosine - EPSILON;
  const travelFraction = (delta: TerraWorldPoint, hit: TerraCapsuleContact | undefined) =>
    hit ? Math.max(0, hit.fraction - skin / Math.hypot(...delta)) : 1;

  function step(fixedDt: number, input: TerraCharacterInput): TerraCharacterState {
    finiteAtLeast(fixedDt, 0, 'timestep');
    const [x, z] = input.movement;
    const intent = Math.hypot(x, z);
    if (!Number.isFinite(intent)) throw new RangeError('Invalid character movement');
    if (fixedDt === 0) return state;

    const prior = state;
    const wantsJump = (input.jump === true || pendingJump) && jumpSpeed > 0;
    let jump = wantsJump && prior.grounded;
    const stride = (walkSpeed * fixedDt) / Math.max(1, intent);
    const horizontal: TerraWorldPoint = [stride * x, 0, stride * z];
    const missing = new Set<string>();
    pendingSweep = undefined;

    function sweep(feet: TerraWorldPoint, delta: TerraWorldPoint) {
      const query = shape(feet, delta);
      const result = collision.sweepCapsule(query);
      if (!result.complete) {
        for (const id of result.missingRegions) missing.add(id);
        const bounds = capsuleSweepBounds(query);
        pendingSweep = pendingSweep ? unionBounds(pendingSweep, bounds) : bounds;
      }
      return result;
    }

    function slide(feet: TerraWorldPoint, delta: TerraWorldPoint, walking: boolean) {
      let remaining = delta, wall = false, floor = false, ceiling = false;
      const planes: TerraWorldPoint[] = [];
      for (let i = 0; i < 5 && Math.hypot(...remaining) > EPSILON; i++) {
        const result = sweep(feet, remaining);
        if (!result.complete) break;
        const hit = result.hit;
        const fraction = travelFraction(remaining, hit);
        feet = addScaled(feet, remaining, fraction);
        if (!hit) break;
        const hasFloor = isWalkable(hit);
        floor ||= hasFloor;
        ceiling ||= hit.normal[1] < -EPSILON;
        // Vertical descent stops on a walkable surface. Steep slopes keep the downhill component.
        if (!walking && hasFloor && remaining[1] < 0) break;
        const normal = walking && !hasFloor && hit.normal[1] > 0 ? flatNormal(hit) : hit.normal;
        if (walking && !hasFloor && Math.hypot(normal[0], normal[2]) > EPSILON) wall = true;
        const tail = addScaled(STILL, remaining, 1 - fraction);
        planes.push(normal);
        remaining = clipAlongContacts(tail, normal, planes);
      }
      return { feet, wall, floor, ceiling };
    }

    function tryStep(feet: TerraWorldPoint, blocked: TerraWorldPoint): TerraWorldPoint | undefined {
      const up: TerraWorldPoint = [0, stepHeight + skin, 0];
      const roof = sweep(feet, up);
      if (!roof.complete || roof.hit) return undefined;
      const raised = addScaled(feet, up, 1);
      const length = Math.hypot(...horizontal);
      const down: TerraWorldPoint = [0, -(stepHeight + skin + Math.max(snapDistance, skin)), 0];

      function land(stride: TerraWorldPoint): TerraWorldPoint | undefined {
        const forward = slide(raised, stride, true).feet;
        if (pendingSweep) return undefined;
        const progress = dot([forward[0] - blocked[0], 0, forward[2] - blocked[2]], horizontal);
        if (progress <= EPSILON * length) return undefined;
        const landing = sweep(forward, down);
        if (!landing.complete || !landing.hit || !isWalkable(landing.hit)) return undefined;
        const landed = addScaled(forward, down, travelFraction(down, landing.hit));
        const rise = landed[1] - feet[1];
        return rise > EPSILON && rise <= stepHeight + skin + EPSILON ? landed : undefined;
      }

      const landed = land(horizontal);
      if (landed || pendingSweep) return landed;
      // At low speed, the normal stride may leave the capsule straddling the
      // stair nose. Sweep up to one extra radius to acquire tread support.
      return land(addScaled(horizontal, horizontal, (radius + skin) / length));
    }

    if (wantsJump && !hasSimulated) {
      const support = sweep(prior.feet, [0, -(skin + radius * 1e-5), 0]);
      jump = support.complete && support.hit !== undefined && isWalkable(support.hit);
    }
    const walked = slide(prior.feet, pendingSweep ? STILL : horizontal, true);
    const stepped = !pendingSweep && prior.grounded && !jump && walked.wall && stepHeight > 0
      ? tryStep(prior.feet, walked.feet) : undefined;
    let feet = stepped ?? walked.feet;
    let grounded = stepped !== undefined;
    let velocity = grounded ? 0 : jump ? jumpSpeed : Math.max(-maxFallSpeed, prior.verticalVelocity - gravity * fixedDt);
    if (!pendingSweep && !grounded) {
      const vertical = slide(feet, [0, velocity * fixedDt, 0], false);
      feet = vertical.feet;
      if ((velocity > 0 && vertical.ceiling) || (velocity < 0 && vertical.floor)) velocity = 0;
      grounded = vertical.floor;
      if (!pendingSweep && !grounded && !jump && velocity <= 0) {
        const probe = prior.grounded ? snapDistance : Math.min(snapDistance, skin + radius * 1e-5);
        if (probe > 0) {
          const down: TerraWorldPoint = [0, -probe, 0];
          const support = sweep(feet, down);
          if (support.complete && support.hit && isWalkable(support.hit)) {
            feet = addScaled(feet, down, travelFraction(down, support.hit));
            grounded = true;
            velocity = 0;
          }
        }
      }
    }

    pendingJump = pendingSweep !== undefined && (jump || (wantsJump && !hasSimulated));
    if (pendingSweep) {
      state = Object.freeze({
        ...prior, waitingForCollision: true, missingRegions: Object.freeze([...missing].sort()),
      });
    } else {
      hasSimulated = true;
      state = Object.freeze({
        feet: Object.freeze(feet), grounded, verticalVelocity: velocity,
        waitingForCollision: false, missingRegions: NO_MISSING,
      });
    }
    return state;
  }

  return {
    get state() { return state; },
    step,
    streamingSource(id, demand = {}) {
      const padding = finiteAtLeast(demand.padding ?? 2, 0, 'streaming padding');
      const priority = demand.priority ?? 10;
      if (!id.trim() || !Number.isFinite(priority)) throw new RangeError('Invalid character streaming source');
      const { min, max } = capsuleSweepBounds(shape(state.feet, STILL));
      const bounds = {
        min: [min[0] - padding, min[1] - padding, min[2] - padding],
        max: [max[0] + padding, max[1] + padding, max[2] + padding],
      } satisfies TerraWorldBounds;
      if (!bounds.min.every(Number.isFinite) || !bounds.max.every(Number.isFinite)) {
        throw new RangeError('Character streaming bounds exceed coordinate range');
      }
      return { id, bounds: pendingSweep ? unionBounds(bounds, pendingSweep) : bounds, domains: COLLISION_ONLY, priority };
    },
  };
}

/** Drive a borrowed controller in the runtime's fixed phase. */
export function createTerraCharacterModule(options: {
  readonly controller: TerraCharacterController;
  readonly input: (frame: FrameContext) => TerraCharacterInput;
  readonly id?: string;
  readonly requires?: readonly ModuleHandle[];
}): Module {
  return {
    id: options.id ?? 'character', requires: options.requires,
    install({ system }) {
      system({ id: 'move', phase: 'fixed', run(frame) {
        options.controller.step(frame.fixedDt, options.input(frame));
        return undefined;
      } });
      return undefined;
    },
  };
}
