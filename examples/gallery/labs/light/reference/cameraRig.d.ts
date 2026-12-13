import type { CONFIG } from './config.js';
import type { Point } from './orbSim.js';
export interface Frame {
  width: number; height: number; aspect: number; dpr: number; distance: number; halfWidth: number; halfHeight: number; centerY: number; pixelSize: number;
}
export function measureFrame(config: typeof CONFIG, options: {
  width: number; height: number; devicePixelRatio: number; maxDpr: number; maxPixels: number;
}): Frame;
export class CameraParallax {
  constructor(config: typeof CONFIG);
  readonly cameraOffset: Point;
  readonly lookAt: Point;
  update(dt: number, orbPosition: Point, frame: Frame): void;
}
