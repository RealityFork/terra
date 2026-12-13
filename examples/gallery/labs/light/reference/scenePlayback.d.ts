import type { Frame, CameraParallax } from './cameraRig.js';
import type { OrbSim, Point } from './orbSim.js';
import type { SwarmSim } from './swarmSim.js';
export const profiles: Readonly<Record<'low' | 'medium' | 'high', { dust: number; cubes: number }>>;
export interface ScenePlayback {
  readonly time: number;
  readonly frame: number;
  readonly fixed: boolean;
  readonly ready: boolean;
  advance(delta: number, step: (dt: number, time: number) => void): number;
}
export type DustStep = (dt: number, time: number, light: {
  position: Point; previous: Point; velocity: Point; shieldRadius: number; wakeGain?: number;
}) => void;
export function setSceneFrame(frame: Frame, orb: OrbSim, swarm: SwarmSim): void;
export function createScenePlayback(params: URLSearchParams): ScenePlayback;
export function stepScene(dt: number, time: number, frame: Frame, orb: OrbSim, camera: CameraParallax,
  swarm: SwarmSim, stepDust: DustStep): void;
export function bindScenePointer(canvas: HTMLElement, orb: OrbSim, playback: ScenePlayback): () => void;
