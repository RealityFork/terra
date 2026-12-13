const DIFFUSE_SH_RGB_COEFFICIENTS = 9 * 3;
const DIFFUSE_SH_VEC4_COEFFICIENTS = 9 * 4;
const DIFFUSE_SH_UNIFORM_FLOATS = DIFFUSE_SH_VEC4_COEFFICIENTS + 4;

/** Packs compact worker RGB coefficients or viewer-padded vec4 coefficients into the viewer uniform ABI. */
export function packTerraSpecularIblViewerDiffuseUniforms(
  coefficients: Float32Array,
  enabled: boolean,
): Float32Array {
  if (!(coefficients instanceof Float32Array) ||
      (coefficients.length !== DIFFUSE_SH_RGB_COEFFICIENTS && coefficients.length !== DIFFUSE_SH_VEC4_COEFFICIENTS)) {
    throw new RangeError('Diffuse SH needs 27 compact RGB or 36 padded vec4 coefficients.');
  }
  for (const value of coefficients) {
    if (!Number.isFinite(value)) throw new RangeError('Diffuse SH uniform coefficients must be finite f32.');
  }
  const uniforms = new Float32Array(DIFFUSE_SH_UNIFORM_FLOATS);
  if (coefficients.length === DIFFUSE_SH_RGB_COEFFICIENTS) {
    for (let index = 0; index < 9; index += 1) {
      const source = index * 3;
      const target = index * 4;
      uniforms[target] = coefficients[source]!;
      uniforms[target + 1] = coefficients[source + 1]!;
      uniforms[target + 2] = coefficients[source + 2]!;
    }
  } else {
    uniforms.set(coefficients, 0);
  }
  uniforms[DIFFUSE_SH_VEC4_COEFFICIENTS] = enabled ? 1 : 0;
  return uniforms;
}

export function commitTerraSpecularIblViewerEnvironment<T>(options: {
  readonly candidate: T;
  readonly getDiffuseIblEnabled: () => boolean;
  readonly writeCandidateUniforms: (candidate: T, enabled: boolean) => void;
  readonly writeBaselineUniforms: (candidate: T, enabled: boolean) => void;
  readonly publish: (candidate: T) => void;
}): void {
  const enabled = options.getDiffuseIblEnabled();
  options.writeCandidateUniforms(options.candidate, enabled);
  options.writeBaselineUniforms(options.candidate, enabled);
  options.publish(options.candidate);
}

export interface TerraSpecularIblViewerTransactionQueue {
  <T>(operation: () => Promise<T>): Promise<T | undefined>;
  cancelPending(): void;
}

export function createTerraSpecularIblViewerTransactionQueue(): TerraSpecularIblViewerTransactionQueue {
  type Pending = {
    readonly operation: () => Promise<unknown>;
    readonly resolve: (value: unknown | undefined) => void;
    readonly reject: (reason: unknown) => void;
  };
  let active = false;
  let pending: Pending | undefined;

  const run = async (item: Pending): Promise<void> => {
    try {
      item.resolve(await item.operation());
    } catch (error) {
      item.reject(error);
    } finally {
      const next = pending;
      pending = undefined;
      if (next) void run(next);
      else active = false;
    }
  };

  const enqueue = <T>(operation: () => Promise<T>): Promise<T | undefined> => new Promise<T | undefined>((resolve, reject) => {
    const item: Pending = { operation, resolve: (value) => resolve(value as T | undefined), reject };
    if (active) {
      pending?.resolve(undefined);
      pending = item;
      return;
    }
    active = true;
    void run(item);
  });
  enqueue.cancelPending = () => {
    pending?.resolve(undefined);
    pending = undefined;
  };
  return enqueue;
}

export interface TerraSpecularIblViewerFrameConditions {
  readonly requested: boolean;
  readonly prepared: boolean;
  readonly directionalShadows: boolean;
  readonly ssao: boolean;
  readonly clusterDraw: boolean;
  readonly compactDraw: boolean;
}

export interface TerraSpecularIblViewerFrameDecision {
  readonly enabled: boolean;
  readonly reason: string;
}

/** Initial viewer subset is direct-only; unsupported modes keep the baseline PBR path. */
export function decideTerraSpecularIblViewerFrame(
  conditions: TerraSpecularIblViewerFrameConditions,
): TerraSpecularIblViewerFrameDecision {
  if (!conditions.requested) return Object.freeze({ enabled: false, reason: 'Specular IBL is off.' });
  if (!conditions.prepared) return Object.freeze({ enabled: false, reason: 'Waiting for a complete HDR environment candidate.' });
  if (conditions.directionalShadows) {
    return Object.freeze({ enabled: false, reason: 'Specular IBL uses Direct mode; turn off directional shadows.' });
  }
  if (conditions.ssao) {
    return Object.freeze({ enabled: false, reason: 'Specular IBL uses Direct mode; turn off SSAO.' });
  }
  if (conditions.clusterDraw || conditions.compactDraw) {
    return Object.freeze({ enabled: false, reason: 'Specular IBL uses Direct draw mode; switch off Cluster/Workgroup compact.' });
  }
  return Object.freeze({ enabled: true, reason: 'Specular IBL active · Direct draw mode.' });
}
