import type { CONFIG } from './config.js';
import type { SwarmSim } from './swarmSim.js';
import type { DustStep } from './scenePlayback.js';
export interface DustSnapshot {
  positions: Float32Array<ArrayBuffer>;
  rotations: Float32Array<ArrayBuffer>;
  velocityHeat: Float32Array<ArrayBuffer>;
}
export function createTerraDustSimulation(swarm: SwarmSim, config: typeof CONFIG, device?: GPUDevice): Promise<{
  readonly buffer: GPUBuffer;
  step: DustStep;
  reset(): void;
  readParticles(): Promise<DustSnapshot>;
  dispose(): void;
}>;
