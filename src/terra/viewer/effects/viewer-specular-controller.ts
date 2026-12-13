import type { TerraDevice } from '../../gpu/device.ts';
import type { TerraEnvironmentGenerationResult, TerraEnvironmentGenerationWorkerClient } from '../../lighting/environment/environment-generation-worker.ts';
import { buildViewerSpecularEnvironment, disposeViewerSpecularEnvironment, type ViewerSpecularEnvironmentState } from './viewer-specular-environment-owner.ts';
import { isViewerSpecularIblAvailable } from './viewer-specular-availability.ts';
import { commitTerraSpecularIblViewerEnvironment, createTerraSpecularIblViewerTransactionQueue } from '../../lighting/environment/specular-ibl-viewer-runtime.ts';

export interface ViewerSpecularControllerContext {
  readonly terra: TerraDevice | undefined;
  readonly sceneUniformBuffer: GPUBuffer | undefined;
  readonly shadowUniformBuffer: GPUBuffer | undefined;
  readonly specularDirectSceneLayout: GPUBindGroupLayout | undefined;
  readonly diffuseShUniformBuffer: GPUBuffer | undefined;
  readonly diffuseIblEnabled: boolean;
  readonly activeSceneHasUnlitMaterials: boolean;
  readonly activeSceneHasSkin: boolean;
  readonly specularPipelines: object | undefined;
  readonly specularIblToggle: HTMLInputElement;
  readonly specularIblStatus: HTMLSpanElement;
  readonly diffuseHdrYaw: HTMLInputElement;
  readonly diffuseHdrStatus: HTMLSpanElement;
  viewerDiffuseHdrBytes: Uint8Array | undefined;
  viewerDiffuseCoefficients: Float32Array;
  viewerDiffuseEnvironmentSourceName: string;
  viewerDiffuseEnvironmentLabel: string;
  viewerDiffuseEnvironmentYaw: number;
  writeDiffuseIblBuffer(buffer: GPUBuffer, coefficients: Float32Array, enabled: boolean): void;
  updateDiffuseIblUi(): void;
}

/** Owns the worker request lifecycle and commits paired specular/diffuse candidates atomically. */
export function createViewerSpecularController(ctx: ViewerSpecularControllerContext) {
  const ownerState: { specularEnvironmentRevision: number; activeSpecularEnvironment: ViewerSpecularEnvironmentState | undefined; activeSpecularForFrame: ViewerSpecularEnvironmentState | undefined } = {
    specularEnvironmentRevision: 0, activeSpecularEnvironment: undefined, activeSpecularForFrame: undefined,
  };
  let specularWorker: TerraEnvironmentGenerationWorkerClient | undefined;
  let specularAbort: AbortController | undefined;
  let specularRequestSequence = 0;
  const enqueueSpecularEnvironmentTransaction = createTerraSpecularIblViewerTransactionQueue();
  let specularPending = false;
  let specularFailureMessage: string | undefined;

async function prepareViewerSpecularCandidate(
  result: TerraEnvironmentGenerationResult,
  sourceRevision: number,
): Promise<ViewerSpecularEnvironmentState> {
  if (!ctx.terra || !ctx.sceneUniformBuffer || !ctx.shadowUniformBuffer || !ctx.specularDirectSceneLayout) {
    throw new Error('Specular viewer resources are not initialized.');
  }
  return buildViewerSpecularEnvironment(result, sourceRevision, {
    device: ctx.terra.device,
    sceneUniformBuffer: ctx.sceneUniformBuffer,
    shadowUniformBuffer: ctx.shadowUniformBuffer,
    specularDirectSceneLayout: ctx.specularDirectSceneLayout,
    existingTextureBytes: ownerState.activeSpecularEnvironment?.gpu.footprint.totalTextureBytes ?? 0,
    writeDiffuseIblBuffer: (buffer, coefficients) =>
      ctx.writeDiffuseIblBuffer(buffer, coefficients, ctx.diffuseIblEnabled),
  });
}

function updateSpecularIblStatus(reason?: string): void {
  ctx.specularIblToggle.disabled = ctx.activeSceneHasUnlitMaterials || !isViewerSpecularIblAvailable(
    ctx.specularPipelines !== undefined,
    ctx.viewerDiffuseHdrBytes !== undefined,
    ctx.activeSceneHasSkin,
  );
  if (!ctx.specularIblToggle.checked) {
    ctx.specularIblStatus.textContent = specularWorker
      ? 'Disabled · baseline direct/SH path.'
      : ctx.specularIblStatus.textContent;
    return;
  }
  const state = ownerState.activeSpecularEnvironment;
  if (reason) {
    ctx.specularIblStatus.textContent = reason;
    return;
  }
  if (specularPending) {
    ctx.specularIblStatus.textContent = state
      ? 'Preparing replacement · previous complete diffuse/specular environment remains active.'
      : 'Preparing HDR environment in Worker · baseline rendering remains active.';
    return;
  }
  if (specularFailureMessage) {
    ctx.specularIblStatus.textContent = specularFailureMessage;
    return;
  }
  if (!state) {
    ctx.specularIblStatus.textContent = ctx.viewerDiffuseHdrBytes
      ? 'No complete specular candidate; baseline rendering remains active.'
      : 'Load a Radiance HDR environment first.';
    return;
  }
  ctx.specularIblStatus.textContent = state.sourceRevision === ownerState.specularEnvironmentRevision
    ? 'Prepared · split-sum specular and matching diffuse SH are ready.'
    : 'Showing the previous complete environment while the selected HDR is not prepared.';
}

function cancelViewerSpecularRequest(): void {
  specularRequestSequence += 1;
  specularAbort?.abort();
  specularAbort = undefined;
  if (specularWorker) specularWorker.cancel();
  enqueueSpecularEnvironmentTransaction.cancelPending();
  specularPending = false;
}

function clearEnvironment(): void {
  const previous = ownerState.activeSpecularEnvironment;
  ownerState.activeSpecularEnvironment = undefined;
  ownerState.activeSpecularForFrame = undefined;
  disposeViewerSpecularEnvironment(previous);
}

function releaseViewerSpecularState(): void {
  cancelViewerSpecularRequest();
  specularWorker?.dispose();
  specularWorker = undefined;
  clearEnvironment();
}

async function prepareViewerSpecularEnvironment(
  bytes: Uint8Array,
  fileName: string,
  sourceRevision: number,
  yawRadians: number,
): Promise<void> {
  if (!specularWorker || !ctx.specularIblToggle.checked) return;
  cancelViewerSpecularRequest();
  const worker = specularWorker;
  const requestSequence = specularRequestSequence;
  const controller = new AbortController();
  specularAbort = controller;
  specularPending = true;
  specularFailureMessage = undefined;
  updateSpecularIblStatus();
  const isCurrent = () => requestSequence === specularRequestSequence &&
    sourceRevision === ownerState.specularEnvironmentRevision && ctx.specularIblToggle.checked &&
    specularWorker === worker && ctx.terra !== undefined && ctx.terra.state === 'active';
  await enqueueSpecularEnvironmentTransaction(async () => {
    if (!isCurrent()) return;
    let candidate: ViewerSpecularEnvironmentState | undefined;
    let previous: ViewerSpecularEnvironmentState | undefined;
    try {
      const result = await worker.prepare({ hdr: bytes, yawRadians, signal: controller.signal });
      if (!isCurrent()) return;
      candidate = await prepareViewerSpecularCandidate(result, sourceRevision);
      if (!isCurrent()) {
        disposeViewerSpecularEnvironment(candidate);
        candidate = undefined;
        return;
      }
      const committed = worker.commitIfCurrent(
        result.generation,
        candidate,
        (next) => {
          commitTerraSpecularIblViewerEnvironment({
            candidate: next,
            getDiffuseIblEnabled: () => ctx.diffuseIblEnabled,
            writeCandidateUniforms: (state, enabled) =>
              ctx.writeDiffuseIblBuffer(state.diffuseShBuffer, state.diffuseCoefficients, enabled),
            writeBaselineUniforms: (state, enabled) => {
              if (!ctx.diffuseShUniformBuffer) throw new Error('Baseline diffuse SH buffer is unavailable.');
              ctx.writeDiffuseIblBuffer(ctx.diffuseShUniformBuffer, state.diffuseCoefficients, enabled);
            },
            publish: (state) => {
              previous = ownerState.activeSpecularEnvironment;
              ownerState.activeSpecularEnvironment = state;
              ownerState.activeSpecularForFrame = undefined;
              candidate = undefined;
            },
          });
        },
        (stale) => disposeViewerSpecularEnvironment(stale),
      );
      if (!committed) {
        candidate = undefined;
        updateSpecularIblStatus('Worker candidate became stale; kept the previous complete environment and baseline.');
        return;
      }
      ctx.viewerDiffuseCoefficients = result.diffuseCoefficients;
      ctx.viewerDiffuseEnvironmentSourceName = fileName;
      ctx.viewerDiffuseEnvironmentLabel = fileName + ' (' + result.width + '×' + result.height + ')';
      ctx.viewerDiffuseHdrBytes = bytes;
      ctx.viewerDiffuseEnvironmentYaw = result.yawRadians;
      ctx.diffuseHdrYaw.value = String(result.yawRadians);
      ctx.updateDiffuseIblUi();
      ctx.diffuseHdrStatus.textContent = 'Environment: ' + ctx.viewerDiffuseEnvironmentLabel +
        ' · yaw ' + result.yawRadians.toFixed(3) + ' radians · paired specular generation ' + result.generation + '.';
      disposeViewerSpecularEnvironment(previous);
      updateSpecularIblStatus();
    } catch (error) {
      if (candidate) disposeViewerSpecularEnvironment(candidate);
      if (requestSequence === specularRequestSequence && !controller.signal.aborted) {
        ctx.diffuseHdrYaw.value = String(ctx.viewerDiffuseEnvironmentYaw);
        specularFailureMessage = 'Specular IBL preparation failed; kept the previous complete environment/baseline: ' +
          (error instanceof Error ? error.message : String(error));
        updateSpecularIblStatus();
      }
    } finally {
      if (requestSequence === specularRequestSequence) {
        specularAbort = undefined;
        specularPending = false;
        updateSpecularIblStatus();
      }
    }
  });
}


return {
  state: ownerState, clearEnvironment,
  prepare: prepareViewerSpecularEnvironment, updateStatus: updateSpecularIblStatus,
  cancel: cancelViewerSpecularRequest, release: releaseViewerSpecularState,
  get worker() { return specularWorker; },
  set worker(value: TerraEnvironmentGenerationWorkerClient | undefined) { specularWorker = value; },
  get failureMessage() { return specularFailureMessage; },
  set failureMessage(value: string | undefined) { specularFailureMessage = value; },
};
}
