import type { TerraStaticLocalGltfLimits } from './static-glb-renderer.ts';
import type { StaticRendererConfig } from './static-renderer-options.ts';
import type { SceneLoadRequest } from './static-renderer-scene-preparation.ts';
import { failStaticRenderer } from './static-renderer-error.ts';
import { estimateStaticGlbCpuBytes } from './static-renderer-scene-budget.ts';
import { decodeTerraDracoGlb } from '../../gltf/gltf-draco.ts';
import { resolveLocalGltfFilesToGlb, type GltfLocalResourceFile } from '../../gltf/gltf-local-files.ts';
import { reserveWorldGiLoaderConversion } from '../../gi/world/geometry/world-gi-loader-admission.ts';
import type { createWorldGiResourceLedger } from '../../gi/world/world-gi-resource-ledger.ts';

interface LocalSceneContext {
  readonly sceneIndex?: number;
  readonly limits: StaticRendererConfig['limits'];
  readonly accounting?: {
    readonly ledger: ReturnType<typeof createWorldGiResourceLedger>;
    readonly allowances: NonNullable<NonNullable<StaticRendererConfig['worldGiOptions']>['sceneAccounting']>;
  };
  assertReady(): void;
  loadSceneBytes(request: SceneLoadRequest): Promise<void>;
}

/**
 * Capture paths and Blob references at the API boundary. Only read their contents
 * once the scene queue admits this load and the conversion workspace is reserved.
 */
export function prepareStaticLocalGltf(
  gltfFile: Blob, resourceFiles: readonly GltfLocalResourceFile[], limits: TerraStaticLocalGltfLimits,
  context: LocalSceneContext,
) {
  const { maxInputBytes, maxSceneCpuBytes, maxSceneGpuBytes, maxSceneTextureBytes, maxPendingInputBytes } = context.limits;
  if (!(gltfFile instanceof Blob) || !Array.isArray(resourceFiles)) {
    failStaticRenderer('Local glTF requires a Blob and resource array');
  }
  if (resourceFiles.length > 1024 || gltfFile.size > maxInputBytes) {
    failStaticRenderer('Local glTF input exceeds renderer limits');
  }
  const resources: GltfLocalResourceFile[] = [];
  let retainedBytes = gltfFile.size;
  for (const resource of resourceFiles) {
    const { path, blob } = resource ?? {};
    if (typeof path !== 'string' || !(blob instanceof Blob)) {
      failStaticRenderer('Each local resource requires a path and Blob');
    }
    resources.push({ path, blob });
    retainedBytes += blob.size;
  }
  const {
    maxWorkspaceBytes = 1024 * 1024 * 1024, bakedSurfaceGi, shadowClusters, dracoDecoder, basisTranscoder, ...options
  } = limits;
  const totalLimit = options.maxTotalResourceBytes ?? maxInputBytes;
  if (!Number.isSafeInteger(totalLimit) || totalLimit <= 0 || totalLimit > maxInputBytes) {
    failStaticRenderer('Local glTF maxTotalResourceBytes must be positive and at most maxInputBytes');
  }
  if (!Number.isSafeInteger(maxWorkspaceBytes) || maxWorkspaceBytes <= 0) {
    failStaticRenderer('Local glTF maxWorkspaceBytes must be a positive safe integer');
  }
  // Source JSON plus two bounded UTF-8 encodings, decoded resources, BIN and GLB.
  // A JSON UTF-16 code unit encodes to at most three UTF-8 bytes.
  const workspaceBytes = gltfFile.size + 9 * totalLimit;
  if (!Number.isSafeInteger(workspaceBytes) || workspaceBytes > maxWorkspaceBytes) {
    failStaticRenderer('Local glTF conversion workspace exceeds maxWorkspaceBytes');
  }
  if (!Number.isSafeInteger(retainedBytes)) failStaticRenderer('Local glTF input size exceeds safe limits');
  const { accounting, sceneIndex, assertReady, loadSceneBytes } = context;
  if (accounting && retainedBytes > maxPendingInputBytes) {
    failStaticRenderer('Accounted local input exceeds reserved pending-input allowance');
  }
  options.maxTotalResourceBytes = totalLimit;

  async function load(): Promise<void> {
    assertReady();
    const conversion = accounting && reserveWorldGiLoaderConversion(accounting.ledger, workspaceBytes);
    try {
      const packed = await resolveLocalGltfFilesToGlb(gltfFile, resources, options);
      const bytes = dracoDecoder ? await decodeTerraDracoGlb(packed, dracoDecoder, totalLimit) : packed;
      assertReady();
      if (bytes.byteLength === 0 || bytes.byteLength > maxInputBytes) {
        failStaticRenderer('Resolved GLB exceeds maxInputBytes');
      }
      const cpuEstimate = estimateStaticGlbCpuBytes(bytes);
      if (cpuEstimate > maxSceneCpuBytes) failStaticRenderer('Scene decoded/packed CPU estimate exceeds configured limit');
      let admission: SceneLoadRequest['admission'];
      if (accounting && conversion) {
        const { allowances } = accounting;
        // The GLB parser has validated the first chunk header during CPU estimation.
        const jsonBytes = new DataView(bytes.buffer, bytes.byteOffset + 12, 4).getUint32(0, true);
        admission = conversion.finish({
          boundsCertified: true, sourceBytes: bytes.byteLength, jsonBytes,
          retainedDocumentUpperBytes: allowances.documentAllowanceBytes,
          sceneCpuUpperBytes: maxSceneCpuBytes,
          decodedPixelsUpper: Math.floor(Math.min(maxSceneTextureBytes, maxSceneCpuBytes - cpuEstimate) / 4),
          decodeWorkspaceUpperBytes: allowances.decodeWorkspaceBytes,
          sceneGpuBufferUpperBytes: maxSceneGpuBytes,
          sceneGpuTextureUpperBytes: 0,
          transientUpperBytes: allowances.transientAllowanceBytes,
        });
      }
      // From this point scene installation owns the admission, including rollback on failure.
      await loadSceneBytes({ bytes, sceneIndex, cpuEstimate, admission, bakedSurfaceGi, shadowClusters, basisTranscoder });
    } catch (error) {
      conversion?.abort();
      throw error;
    }
  }

  return { retainedBytes, load };
}
