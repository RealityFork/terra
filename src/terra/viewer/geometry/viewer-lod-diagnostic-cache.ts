import type { MeshLodSelectionOptions, PerspectiveLodCamera } from '../../geometry/lod.ts';
import type { LocalBoundingSphere } from '../../geometry/instance-position-lod.ts';

export type ViewerLodDiagnosticCamera = Omit<PerspectiveLodCamera, 'conservativeMaxStretch'>;
export type ViewerLodDiagnosticOptions = Pick<MeshLodSelectionOptions, 'pixelTolerance' | 'hysteresisPixels'>;

/**
 * Single-entry cache for immutable, selection-only LOD diagnostics.
 *
 * Equality is exact over the prepared-set identity, all 16 affine modelView
 * components, local sphere values, camera values, and diagnostic options. Call
 * it once per instance; changes to any key field force recomputation. The
 * prepared set and all data reachable through it must remain immutable while
 * cached, because only its object identity is checked. Treat the returned value
 * as immutable too; cache hits return the same reference. The compute callback
 * must be synchronous and must not mutate the inputs.
 */
export class ViewerLodDiagnosticCache<T> {
  private valid = false;
  private preparedIdentity: object | undefined;
  private readonly matrix = new Float64Array(16);
  private centerX = 0;
  private centerY = 0;
  private centerZ = 0;
  private sphereRadius = 0;
  private fov = 0;
  private viewportHeight = 0;
  private nearPlane = 0;
  private pixelTolerance = 0;
  private hysteresisPixels = 0;
  private cachedValue: T | undefined;
  private computing = false;
  private hitsValue = 0;
  private missesValue = 0;
  private lastHitValue = false;

  get hitCount(): number { return this.hitsValue; }
  get missCount(): number { return this.missesValue; }
  get lastHit(): boolean { return this.lastHitValue; }

  getOrCompute(
    preparedIdentity: object,
    sphere: LocalBoundingSphere,
    modelViewMatrix: ArrayLike<number>,
    camera: ViewerLodDiagnosticCamera,
    options: ViewerLodDiagnosticOptions,
    compute: () => T,
  ): T {
    if (this.computing) throw new Error('LOD diagnostic cache does not allow reentrant computation');
    if (preparedIdentity === null || typeof preparedIdentity !== 'object') {
      throw new Error('prepared LOD identity must be an object');
    }
    if (sphere === null || typeof sphere !== 'object' || !Array.isArray(sphere.center) ||
        sphere.center.length !== 3 || !sphere.center.every(Number.isFinite) ||
        !Number.isFinite(sphere.radius) || sphere.radius < 0) {
      throw new Error('LOD diagnostic sphere must be finite with a nonnegative radius');
    }
    if (modelViewMatrix === null || modelViewMatrix === undefined || modelViewMatrix.length !== 16) {
      throw new Error('LOD diagnostic modelViewMatrix must contain 16 values');
    }
    for (let index = 0; index < 16; index += 1) {
      if (!Number.isFinite(modelViewMatrix[index])) {
        throw new Error('LOD diagnostic modelViewMatrix must contain only finite values');
      }
    }
    if (modelViewMatrix[3] !== 0 || modelViewMatrix[7] !== 0 ||
        modelViewMatrix[11] !== 0 || modelViewMatrix[15] !== 1) {
      throw new Error('LOD diagnostic modelViewMatrix must be affine');
    }
    if (camera === null || typeof camera !== 'object' ||
        !Number.isFinite(camera.verticalFovRadians) || camera.verticalFovRadians <= 0 ||
        camera.verticalFovRadians >= Math.PI ||
        !Number.isFinite(camera.viewportHeightPixels) || camera.viewportHeightPixels <= 0 ||
        !Number.isFinite(camera.nearPlane) || camera.nearPlane <= 0) {
      throw new Error('LOD diagnostic camera is invalid');
    }
    if (options === null || typeof options !== 'object' ||
        !Number.isFinite(options.pixelTolerance) || options.pixelTolerance <= 0) {
      throw new Error('LOD diagnostic pixelTolerance must be finite and positive');
    }
    const hysteresisPixels = options.hysteresisPixels ?? 0;
    if (!Number.isFinite(hysteresisPixels) || hysteresisPixels < 0 ||
        hysteresisPixels >= options.pixelTolerance) {
      throw new Error('LOD diagnostic hysteresisPixels must be finite, nonnegative, and below pixelTolerance');
    }

    let sameKey = this.valid && this.preparedIdentity === preparedIdentity &&
      this.centerX === sphere.center[0] &&
      this.centerY === sphere.center[1] &&
      this.centerZ === sphere.center[2] &&
      this.sphereRadius === sphere.radius &&
      this.fov === camera.verticalFovRadians &&
      this.viewportHeight === camera.viewportHeightPixels &&
      this.nearPlane === camera.nearPlane &&
      this.pixelTolerance === options.pixelTolerance &&
      this.hysteresisPixels === hysteresisPixels;
    if (sameKey) {
      for (let index = 0; index < 16; index += 1) {
        if (this.matrix[index] !== modelViewMatrix[index]) {
          sameKey = false;
          break;
        }
      }
    }
    if (sameKey) {
      this.hitsValue += 1;
      this.lastHitValue = true;
      return this.cachedValue as T;
    }

    this.valid = false;
    this.cachedValue = undefined;
    this.lastHitValue = false;
    this.computing = true;
    let value: T;
    try {
      value = compute();
    } finally {
      this.computing = false;
    }
    for (let index = 0; index < 16; index += 1) this.matrix[index] = modelViewMatrix[index]!;
    this.preparedIdentity = preparedIdentity;
    this.centerX = sphere.center[0];
    this.centerY = sphere.center[1];
    this.centerZ = sphere.center[2];
    this.sphereRadius = sphere.radius;
    this.fov = camera.verticalFovRadians;
    this.viewportHeight = camera.viewportHeightPixels;
    this.nearPlane = camera.nearPlane;
    this.pixelTolerance = options.pixelTolerance;
    this.hysteresisPixels = hysteresisPixels;
    this.cachedValue = value;
    this.valid = true;
    this.missesValue += 1;
    return value;
  }

  clear(): void {
    this.valid = false;
    this.preparedIdentity = undefined;
    this.cachedValue = undefined;
    this.hitsValue = 0;
    this.missesValue = 0;
    this.lastHitValue = false;
  }
}
