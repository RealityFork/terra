import { TERRA_CROWD_INSTANCE_FLOATS as stride, TERRA_CROWD_PHASES }
  from '@realityfork/terra/render';
import type { V3 } from './common.ts';

const combatRadius = 10;
const gridSize = 24;
const knockoutTime = 0.33;
const factions: readonly V3[] = [[1, 0.36, 0.18], [0.19, 0.76, 1], [0.30, 1, 0.53], [0.92, 0.66, 0.23]];

interface Unit {
  readonly team: number;
  readonly model: number;
  readonly phase: number;
  x: number;
  z: number;
  heading: number;
  speed: number;
  size: number;
  targetX: number;
  targetZ: number;
  life: number;
  delay: number;
  contact: number;
  loser: boolean;
  cooldown: number;
}

interface CrowdRows {
  readonly near: Float32Array<ArrayBuffer>;
  readonly far: Float32Array<ArrayBuffer>;
  nearCount: number;
  farCount: number;
}

const clamp01 = (x: number) => Math.max(0, Math.min(1, x));
const smooth = (x: number) => { const t = clamp01(x); return t * t * (3 - 2 * t); };

export function createCrowdSkirmish(maximum: number, knockout: (x: number, z: number, size: number, heading: number) => void) {
  let randomState = 0x31c4915;
  const random = () => {
    randomState ^= randomState << 13;
    randomState ^= randomState >>> 17;
    randomState ^= randomState << 5;
    return (randomState >>> 0) / 0x100000000;
  };
  const groups: CrowdRows[] = Array.from({ length: 3 }, () => ({
    near: new Float32Array(Math.ceil(maximum / 3) * stride),
    far: new Float32Array(Math.ceil(maximum / 3) * stride),
    nearCount: 0,
    farCount: 0,
  }));
  const units: Unit[] = [];
  const heads = new Int32Array(gridSize * gridSize * factions.length);
  const links = new Int32Array(maximum);
  let defeated = 0;

  function target(unit: Unit) {
    const angle = random() * Math.PI * 2;
    const radius = 0.6 + Math.sqrt(random()) * (combatRadius - 1.2);
    unit.targetX = Math.cos(angle) * radius;
    unit.targetZ = Math.sin(angle) * radius;
  }

  function spawn(unit: Unit, first: boolean) {
    const angle = unit.team * Math.PI / 2 + (random() - 0.5) * 1.22;
    const radius = 14 + random() * 33 + (first ? 0 : 6);
    unit.x = Math.sin(angle) * radius;
    unit.z = Math.cos(angle) * radius;
    unit.speed = 3.1 + random() * 3.1;
    unit.size = 0.94 + random() * 0.43;
    unit.life = first ? 0.3 : 0;
    unit.cooldown = 0;
    unit.loser = false;
    unit.contact = -1;
    unit.delay = first ? 0 : 0.08 + random() * 0.47;
    target(unit);
    unit.heading = Math.atan2(unit.targetX - unit.x, unit.targetZ - unit.z);
  }

  function setPopulation(count: number) {
    units.length = Math.min(units.length, count);
    while (units.length < count) {
      const i = units.length;
      const unit: Unit = { team: i % factions.length, model: i % groups.length, phase: Math.floor(random() * TERRA_CROWD_PHASES),
        x: 0, z: 0, heading: 0, speed: 0, size: 1, targetX: 0, targetZ: 0, life: 0,
        delay: 0, contact: -1, loser: false, cooldown: 0 };
      spawn(unit, true);
      units.push(unit);
    }
  }

  function step(dt: number) {
    heads.fill(-1);
    for (let index = 0; index < units.length; index++) {
      const unit = units[index]!;
      if (unit.delay > 0) {
        unit.delay -= dt;
        continue;
      }
      unit.life += dt;
      if (unit.contact >= 0) {
        const previous = unit.contact;
        unit.contact += dt;
        if (unit.loser) {
          if (previous < knockoutTime && unit.contact >= knockoutTime) {
            defeated++;
            knockout(unit.x, unit.z, unit.size, unit.heading);
          }
          if (unit.contact >= 0.76) spawn(unit, false);
        } else if (unit.contact >= 0.61) {
          unit.contact = -1;
          unit.cooldown = 0.48 + random() * 0.32;
          target(unit);
        }
        continue;
      }

      unit.cooldown = Math.max(0, unit.cooldown - dt);
      const dx = unit.targetX - unit.x, dz = unit.targetZ - unit.z;
      const distance = Math.hypot(dx, dz);
      if (distance < 0.55) target(unit);
      else {
        const desired = Math.atan2(dx, dz);
        const difference = desired - unit.heading;
        unit.heading += Math.atan2(Math.sin(difference), Math.cos(difference)) * Math.min(1, dt * 7);
        const advance = Math.min(distance, unit.speed * dt);
        unit.x += Math.sin(unit.heading) * advance;
        unit.z += Math.cos(unit.heading) * advance;
      }
      if (unit.cooldown > 0 || unit.x * unit.x + unit.z * unit.z > combatRadius * combatRadius) continue;
      const x = Math.floor(unit.x + gridSize / 2);
      const z = Math.floor(unit.z + gridSize / 2);
      const cell = (z * gridSize + x) * factions.length + unit.team;
      links[index] = heads[cell]!;
      heads[cell] = index;
    }
    for (const unit of units) {
      if (unit.contact >= 0 || unit.cooldown > 0 || unit.delay > 0 ||
          unit.x * unit.x + unit.z * unit.z > combatRadius * combatRadius) continue;
      const x = Math.floor(unit.x + gridSize / 2);
      const z = Math.floor(unit.z + gridSize / 2);
      let enemy: Unit | undefined;
      let best = 1.25;
      for (let row = z - 1; row <= z + 1; row++) for (let col = x - 1; col <= x + 1; col++) {
        const cell = (row * gridSize + col) * factions.length;
        for (let team = 0; team < factions.length; team++) {
          if (team === unit.team) continue;
          let candidate = heads[cell + team]!;
          // Limit dense cell work. A match will remove both units from admission for this step.
          for (let attempt = 0; candidate >= 0 && attempt < 6; attempt++) {
            const other = units[candidate]!;
            candidate = links[candidate]!;
            if (other.contact >= 0) continue;
            const dx = unit.x - other.x, dz = unit.z - other.z;
            const distance = dx * dx + dz * dz;
            if (distance < best) { enemy = other; best = distance; }
          }
        }
      }
      if (!enemy) continue;
      const heading = Math.atan2(enemy.x - unit.x, enemy.z - unit.z);
      unit.heading = heading;
      enemy.heading = heading + Math.PI;
      unit.contact = enemy.contact = 0;
      unit.loser = random() < 0.5;
      enemy.loser = !unit.loser;
    }
  }

  function pack(eye: V3, screenFocal: number) {
    for (const group of groups) { group.nearCount = 0; group.farCount = 0; }
    for (const unit of units) {
      if (unit.delay > 0) continue;
      const t = unit.contact;
      const fighting = t >= 0;
      if (unit.loser && t >= knockoutTime) continue;
      const thrust = fighting ? Math.sin(Math.PI * clamp01(t / 0.52)) : 0;
      const push = unit.loser ? 0 : thrust * 0.28;
      const scale = unit.size * (0.32 + 0.68 * smooth(unit.life / 0.24));
      const distance = Math.hypot(unit.x - eye[0], eye[1], unit.z - eye[2]);
      const detail = screenFocal * scale / Math.max(1, distance) > 24;
      const group = groups[unit.model]!;
      const data = detail ? group.near : group.far;
      const at = (detail ? group.nearCount++ : group.farCount++) * stride;
      data[at] = unit.x + Math.sin(unit.heading) * push;
      data[at + 1] = 0.03 + 0.11 * thrust;
      data[at + 2] = unit.z + Math.cos(unit.heading) * push;
      data[at + 3] = unit.heading;
      data[at + 4] = scale;
      data[at + 5] = unit.phase;
      data[at + 6] = fighting ? smooth(t / 0.13) : 0;
      data[at + 7] = unit.loser ? -0.14 * thrust : 0.21 * thrust;
      const color = factions[unit.team]!;
      data[at + 8] = color[0];
      data[at + 9] = color[1];
      data[at + 10] = color[2];
      data[at + 11] = 0;
    }
    for (const group of groups) group.near.set(group.far.subarray(0, group.farCount * stride), group.nearCount * stride);
    return groups;
  }

  return { setPopulation, step, pack, get defeated() { return defeated; } };
}
