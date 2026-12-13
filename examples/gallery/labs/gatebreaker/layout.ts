export const arena = { minX: -13.1, maxX: 13.1, minZ: -11.75, maxZ: 17.4 };
export const gate = { z: -10.6, width: 5.5, health: 100 };
export const waves = [
  { starts: 0, count: 84, every: .25, formation: 3, entrances: [0] },
  { starts: 16, count: 164, every: .22, formation: 4, entrances: [-1, 1] },
  { starts: 34, count: 280, every: .26, formation: 6, entrances: [0, -1, 1] },
] as const;
export const duration = 56;
export const enemyCapacity = waves.reduce((total, wave) => total + wave.count, 0);

export const props = [
  { kind: 'cart', x: -2.3, z: 1.4, yaw: -.24 },
  { kind: 'cart', x: 5.2, z: 10.6, yaw: .4 },
  { kind: 'crate', x: -.9, z: 7.2, yaw: .2 },
  { kind: 'crate', x: -3.15, z: 8.4, yaw: -.35 },
  { kind: 'crate', x: 3.4, z: 3.85, yaw: .64 },
  { kind: 'crate', x: 4.45, z: 4.8, yaw: -.3 },
  { kind: 'crate', x: -7.9, z: 4.1, yaw: -.45 },
  { kind: 'crate', x: 8.9, z: 4.6, yaw: -.16 },
  { kind: 'crate', x: 6.2, z: -5.2, yaw: -.05 },
  { kind: 'crate', x: -6.5, z: -5.4, yaw: -.18 },
] as const;

export function heightAt(z: number) {
  return Math.max(0, Math.min(z - 5, 12.5)) * .035;
}
