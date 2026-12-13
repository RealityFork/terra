/** Validate core glTF asset version metadata for importers that support 2.0. */
export class GltfAssetVersionError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'GltfAssetVersionError';
  }
}

/**
 * Validate the asset.version/minVersion pair and enforce this engine's
 * current glTF 2.0 support policy.
 */
export function validateGltfAssetVersion(assetValue: unknown): void {
  if (assetValue === null || typeof assetValue !== 'object' || Array.isArray(assetValue)) {
    throw new GltfAssetVersionError('asset must be an object');
  }

  const asset = assetValue as Record<string, unknown>;
  const version = parseVersion(asset.version, 'asset.version');
  const minVersion = asset.minVersion === undefined
    ? undefined
    : parseVersion(asset.minVersion, 'asset.minVersion');

  if (minVersion && compareVersions(minVersion, version) > 0) {
    throw new GltfAssetVersionError('asset.minVersion must not exceed asset.version');
  }

  if (version.major !== 2 || version.minor !== 0) {
    throw new GltfAssetVersionError(`Unsupported glTF asset.version ${String(asset.version)}; expected 2.0`);
  }

  if (minVersion && compareVersions(minVersion, { major: 2, minor: 0 }) > 0) {
    throw new GltfAssetVersionError(`Unsupported glTF asset.minVersion ${String(asset.minVersion)}; maximum supported is 2.0`);
  }
}

interface Version {
  major: number;
  minor: number;
}

function parseVersion(value: unknown, label: string): Version {
  if (typeof value !== 'string' || !/^(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)$/.test(value)) {
    throw new GltfAssetVersionError(`${label} must be a valid major.minor version string`);
  }
  const [major, minor] = value.split('.').map(Number);
  return { major: major!, minor: minor! };
}

function compareVersions(left: Version, right: Version): number {
  if (left.major !== right.major) return left.major - right.major;
  return left.minor - right.minor;
}
