import type { CONFIG } from './config.js';
export interface Point { x: number; y: number; z: number }
export class OrbSim {
  constructor(config: typeof CONFIG);
  readonly position: Point;
  readonly previous: Point;
  readonly velocity: Point;
  shieldScale: number;
  reveal: number;
  intensityFactor: number;
  pointer: { pressed: boolean };
  setBounds(halfWidth: number, halfHeight: number, centerY: number): void;
  setPointerNDC(x: number, y: number, now: number, clientX: number, clientY: number): void;
  applyPointerHit(x: number, y: number, z: number): void;
  update(dt: number, time: number, now: number): void;
}
