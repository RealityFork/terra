export type ViewerOrbitVec3 = readonly [number, number, number];

export interface ViewerOrbitPose {
  readonly eye: readonly [number, number, number];
  readonly distance: number;
}

export interface TerraOrbitCameraOptions {
  readonly azimuth?: number;
  readonly elevation?: number;
  readonly minZoom?: number;
  readonly maxZoom?: number;
  readonly poleLimit?: number;
  readonly wheelExponentLimit?: number;
}

/** CPU orbit/zoom state. Defaults preserve the GLB viewer's original camera. */
export class ViewerOrbitCamera {
  private azimuth: number;
  private elevation: number;
  private zoomFactor = 1;
  private readonly initialAzimuth: number;
  private readonly initialElevation: number;
  private readonly minZoom: number;
  private readonly maxZoom: number;
  private readonly poleLimit: number;
  private readonly wheelExponentLimit: number;

  constructor(options: TerraOrbitCameraOptions = {}) {
    this.initialAzimuth = options.azimuth ?? Math.atan2(0.55, 1);
    this.initialElevation = options.elevation ?? Math.asin(0.42 / Math.hypot(0.55, 0.42, 1));
    this.minZoom = options.minZoom ?? 0.25;
    this.maxZoom = options.maxZoom ?? 8;
    this.poleLimit = options.poleLimit ?? Math.PI / 2 - 0.02;
    this.wheelExponentLimit = options.wheelExponentLimit ?? 4;
    if (![this.initialAzimuth, this.initialElevation, this.minZoom, this.maxZoom, this.poleLimit, this.wheelExponentLimit].every(Number.isFinite) ||
        this.minZoom <= 0 || this.minZoom > 1 || this.maxZoom < 1 ||
        this.poleLimit <= 0 || this.poleLimit >= Math.PI / 2 || Math.abs(this.initialElevation) > this.poleLimit ||
        this.wheelExponentLimit <= 0) throw new RangeError('Invalid orbit camera options');
    this.azimuth = this.initialAzimuth;
    this.elevation = this.initialElevation;
  }

  orbit(deltaX: number, deltaY: number, viewportWidth: number, viewportHeight: number): void {
    if (![deltaX, deltaY].every(Number.isFinite) ||
        !Number.isFinite(viewportWidth) || viewportWidth <= 0 ||
        !Number.isFinite(viewportHeight) || viewportHeight <= 0) {
      throw new RangeError('orbit deltas and viewport dimensions must be finite, with positive dimensions');
    }
    const azimuth = this.azimuth - deltaX / viewportWidth * 2 * Math.PI;
    const elevation = this.elevation + deltaY / viewportHeight * Math.PI;
    if (!Number.isFinite(azimuth) || !Number.isFinite(elevation)) throw new RangeError('orbit update exceeds the representable range');
    this.azimuth = azimuth;
    this.elevation = Math.max(-this.poleLimit, Math.min(this.poleLimit, elevation));
  }

  zoomByWheel(deltaY: number): void {
    if (!Number.isFinite(deltaY)) throw new RangeError('wheel delta must be finite');
    const boundedExponent = Math.max(-this.wheelExponentLimit, Math.min(this.wheelExponentLimit, deltaY * 0.001));
    this.zoomFactor = Math.max(this.minZoom, Math.min(this.maxZoom, this.zoomFactor * Math.exp(boundedExponent)));
  }

  pose(
    center: ViewerOrbitVec3,
    fitDistance: number,
    minimumDistance: number,
  ): ViewerOrbitPose {
    if (!Array.isArray(center) || center.length !== 3 || !center.every(Number.isFinite) ||
        !Number.isFinite(fitDistance) || fitDistance <= 0 ||
        !Number.isFinite(minimumDistance) || minimumDistance < 0) {
      throw new RangeError('camera center and fit/minimum distances are invalid');
    }
    const distance = Math.max(minimumDistance, Math.min(fitDistance * this.maxZoom, fitDistance * this.zoomFactor));
    if (!Number.isFinite(distance)) throw new RangeError('camera distance exceeds the representable range');
    const horizontal = Math.cos(this.elevation);
    const direction: [number, number, number] = [
      Math.sin(this.azimuth) * horizontal,
      Math.sin(this.elevation),
      Math.cos(this.azimuth) * horizontal,
    ];
    const eye: [number, number, number] = [
      center[0] + direction[0] * distance,
      center[1] + direction[1] * distance,
      center[2] + direction[2] * distance,
    ];
    if (!eye.every(Number.isFinite)) throw new RangeError('camera eye exceeds the representable range');
    return Object.freeze({
      eye: Object.freeze(eye) as readonly [number, number, number],
      distance,
    });
  }

  reset(): void {
    this.azimuth = this.initialAzimuth;
    this.elevation = this.initialElevation;
    this.zoomFactor = 1;
  }

  get angles(): Readonly<{ azimuth: number; elevation: number }> {
    return Object.freeze({ azimuth: this.azimuth, elevation: this.elevation });
  }

  get zoom(): number {
    return this.zoomFactor;
  }

  get isDefault(): boolean {
    return this.zoomFactor === 1 &&
      Math.abs(this.azimuth - this.initialAzimuth) <= 1e-12 &&
      Math.abs(this.elevation - this.initialElevation) <= 1e-12;
  }
}
