import type { CONFIG } from './config.js';
import type { Frame } from './cameraRig.js';
import type { Point } from './orbSim.js';
export interface ParticleFamily {
  pos: Float32Array; vel: Float32Array; rot: Float32Array; ang: Float32Array;
  data: Float32Array; home: Float32Array<ArrayBuffer>;
}
export class SwarmSim {
  constructor(options: { config: typeof CONFIG; dustCount: number; cubeCount: number; frame: Frame; simulateDust: boolean });
  readonly cubes: ParticleFamily;
  readonly dust: ParticleFamily;
  readonly activeDust: number;
  readonly activeCubes: number;
  reveal: number;
  pixelSize: number;
  setFrame(frame: Frame): void;
  update(dt: number, time: number, orb: {
    position: Point; previous: Point; velocity: Point; shieldRadius: number;
  }): void;
}
