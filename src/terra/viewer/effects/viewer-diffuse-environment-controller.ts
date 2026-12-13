import { packDiffuseEnvironmentSHForGpu, projectDiffuseEnvironmentSH, type createTerraProceduralDiffuseEnvironment } from '../../lighting/environment/diffuse-ibl.ts';
import { projectTerraRgbeDiffuseEnvironment } from '../../lighting/environment/rgbe-diffuse-ibl.ts';
import { normalizeTerraEnvironmentYawRadians } from '../../lighting/environment/environment-generation-worker.ts';
import { disposeViewerSpecularEnvironment, type ViewerSpecularEnvironmentState } from './viewer-specular-environment-owner.ts';

export interface ViewerDiffuseEnvironmentState {
  viewerDiffuseCoefficients: Float32Array;
  viewerDiffuseEnvironmentLabel: string;
  viewerDiffuseEnvironmentSourceName: string;
  viewerDiffuseHdrBytes: Uint8Array | undefined;
  viewerDiffuseEnvironmentYaw: number;
  diffuseHdrRequestSequence: number;
}

export interface ViewerDiffuseEnvironmentContext {
  readonly terra: object | undefined;
  readonly diffuseShUniformBuffer: GPUBuffer | undefined;
  readonly diffuseIblEnabled: boolean;
  activeSpecularEnvironment: ViewerSpecularEnvironmentState | undefined;
  activeSpecularForFrame: ViewerSpecularEnvironmentState | undefined;
  readonly initialState: ViewerDiffuseEnvironmentState;
  specularEnvironmentRevision: number;
  readonly viewerDiffuseEnvironmentSource: ReturnType<typeof createTerraProceduralDiffuseEnvironment>;
  readonly viewerProceduralDiffuseCoefficients: Float32Array;
  readonly diffuseIblStatus: HTMLSpanElement;
  readonly specularIblToggle: HTMLInputElement;
  readonly diffuseHdrYaw: HTMLInputElement;
  readonly diffuseHdrStatus: HTMLSpanElement;
  readonly diffuseHdrFile: HTMLInputElement;
  readonly MAX_VIEWER_HDR_INPUT_BYTES: number;
  readonly MAX_VIEWER_HDR_PIXELS: number;
  writeDiffuseIblBuffer(buffer: GPUBuffer, coefficients: Float32Array, enabled: boolean): void;
  cancelViewerSpecularRequest(): void;
  prepareViewerSpecularEnvironment(bytes: Uint8Array, name: string, revision: number, yaw: number): Promise<void>;
  updateSpecularIblStatus(reason?: string): void;
}

export function createViewerDiffuseEnvironmentController(ctx: ViewerDiffuseEnvironmentContext) {
const state: ViewerDiffuseEnvironmentState = { ...ctx.initialState };
function writeDiffuseIblUniforms(coefficients: Float32Array = state.viewerDiffuseCoefficients): void {
  if (!ctx.terra || !ctx.diffuseShUniformBuffer) throw new Error('WebGPU diffuse environment is not ready.');
  ctx.writeDiffuseIblBuffer(ctx.diffuseShUniformBuffer, coefficients, ctx.diffuseIblEnabled);
  if (ctx.activeSpecularEnvironment) {
    ctx.writeDiffuseIblBuffer(
      ctx.activeSpecularEnvironment.diffuseShBuffer,
      ctx.activeSpecularEnvironment.diffuseCoefficients,
      ctx.diffuseIblEnabled,
    );
  }
}

function updateDiffuseIblUi(): void {
  ctx.diffuseIblStatus.textContent = ctx.diffuseIblEnabled
    ? 'Enabled · static ' + state.viewerDiffuseEnvironmentLabel + ' diffuse SH; glTF occlusion modulates this diffuse term only. This is not dynamic GI.'
    : 'Disabled · direct lighting only.';
}

function useDiffuseEnvironment(
  coefficients: Float32Array,
  label: string,
  hdrBytes?: Uint8Array,
  yawRadians = state.viewerDiffuseEnvironmentYaw,
  sourceName = label,
): void {
  writeDiffuseIblUniforms(coefficients);
  state.viewerDiffuseCoefficients = coefficients;
  state.viewerDiffuseEnvironmentLabel = label;
  state.viewerDiffuseEnvironmentSourceName = sourceName;
  state.viewerDiffuseHdrBytes = hdrBytes;
  state.viewerDiffuseEnvironmentYaw = yawRadians;
  if (!ctx.specularIblToggle.checked && ctx.activeSpecularEnvironment) {
    const previous = ctx.activeSpecularEnvironment;
    ctx.activeSpecularEnvironment = undefined;
    ctx.activeSpecularForFrame = undefined;
    disposeViewerSpecularEnvironment(previous);
  }
  ctx.diffuseHdrYaw.value = String(yawRadians);
  updateDiffuseIblUi();
  ctx.diffuseHdrStatus.textContent = 'Environment: ' + label + ' · yaw ' + yawRadians.toFixed(3) + ' radians.';
  ctx.updateSpecularIblStatus();
}

function applyLocalDiffuseHdr(bytes: Uint8Array, fileName: string, requestId: number): void {
  if (requestId !== state.diffuseHdrRequestSequence) return;
  let yaw: number;
  try {
    yaw = normalizeTerraEnvironmentYawRadians(ctx.diffuseHdrYaw.valueAsNumber);
  } catch (error) {
    ctx.diffuseHdrYaw.value = String(state.viewerDiffuseEnvironmentYaw);
    ctx.diffuseHdrStatus.textContent = 'HDR load failed: ' +
      (error instanceof Error ? error.message : String(error)) + ' · kept ' + state.viewerDiffuseEnvironmentLabel + '.';
    return;
  }
  ctx.diffuseHdrYaw.value = String(yaw);
  const sourceRevision = ++ctx.specularEnvironmentRevision;
  if (ctx.specularIblToggle.checked) {
    void ctx.prepareViewerSpecularEnvironment(bytes, fileName, sourceRevision, yaw);
    ctx.diffuseHdrStatus.textContent = 'Preparing ' + fileName + ' in the bounded environment Worker; previous complete environment remains active.';
    return;
  }
  ctx.cancelViewerSpecularRequest();
  try {
    const environment = projectTerraRgbeDiffuseEnvironment(bytes, {
      yawRadians: yaw,
      limits: { maxInputBytes: ctx.MAX_VIEWER_HDR_INPUT_BYTES, maxPixels: ctx.MAX_VIEWER_HDR_PIXELS },
    });
    const coefficients = packDiffuseEnvironmentSHForGpu(environment);
    const label = fileName + ' (' + environment.sourceWidth + '×' + environment.sourceHeight + ')';
    useDiffuseEnvironment(coefficients, label, bytes, yaw, fileName);
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    ctx.diffuseHdrStatus.textContent = 'HDR load failed: ' + message + ' · kept ' + state.viewerDiffuseEnvironmentLabel + '.';
  }
}

async function loadLocalDiffuseHdr(file: File): Promise<void> {
  const requestId = ++state.diffuseHdrRequestSequence;
  // A newer selection invalidates any older worker candidate immediately,
  // even if this file later fails size validation or asynchronous reading.
  ctx.cancelViewerSpecularRequest();
  if (file.size > ctx.MAX_VIEWER_HDR_INPUT_BYTES) {
    ctx.diffuseHdrStatus.textContent = 'HDR load failed: file exceeds ' +
      (ctx.MAX_VIEWER_HDR_INPUT_BYTES / (1024 * 1024)) + ' MiB · kept ' + state.viewerDiffuseEnvironmentLabel + '.';
    ctx.diffuseHdrFile.value = '';
    return;
  }
  ctx.diffuseHdrStatus.textContent = 'Reading local ' + file.name + '…';
  try {
    const bytes = new Uint8Array(await file.arrayBuffer());
    if (requestId !== state.diffuseHdrRequestSequence) return;
    applyLocalDiffuseHdr(bytes, file.name, requestId);
  } catch (error) {
    if (requestId !== state.diffuseHdrRequestSequence) return;
    ctx.diffuseHdrStatus.textContent = 'HDR load failed: ' +
      (error instanceof Error ? error.message : String(error)) + ' · kept ' + state.viewerDiffuseEnvironmentLabel + '.';
  } finally {
    if (requestId === state.diffuseHdrRequestSequence) ctx.diffuseHdrFile.value = '';
  }
}

function generatedDiffuseHdrFixture(): Uint8Array {
  const width = 32, height = 16;
  const header = new TextEncoder().encode('#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y ' + height + ' +X ' + width + '\n');
  const bytes = Array.from(header);
  for (let y = 0; y < height; y += 1) {
    bytes.push(2, 2, width >> 8, width & 255);
    const row = Array.from({ length: width }, (_, x) =>
      x >= 21 && x <= 23 && y >= 6 && y <= 8 ? [255, 180, 96, 143] : [12, 16, 24, 132]);
    for (let channel = 0; channel < 4; channel += 1) {
      bytes.push(width, ...row.map((pixel) => pixel[channel]!));
    }
  }
  return new Uint8Array(bytes);
}

function resetDiffuseHdrEnvironment(): void {
  state.diffuseHdrRequestSequence += 1;
  ctx.specularEnvironmentRevision += 1;
  ctx.cancelViewerSpecularRequest();
  disposeViewerSpecularEnvironment(ctx.activeSpecularEnvironment);
  ctx.activeSpecularEnvironment = undefined;
  ctx.activeSpecularForFrame = undefined;
  try {
    useDiffuseEnvironment(ctx.viewerProceduralDiffuseCoefficients, 'procedural 128×64', undefined, 0.27, 'procedural 128×64');
    ctx.updateSpecularIblStatus('Specular IBL requires a selected or generated Radiance HDR environment.');
  } catch (error) {
    ctx.diffuseHdrStatus.textContent = 'Could not revert environment: ' +
      (error instanceof Error ? error.message : String(error)) + ' · kept ' + state.viewerDiffuseEnvironmentLabel + '.';
  }
}

function reprojectDiffuseEnvironmentForYaw(): void {
  state.diffuseHdrRequestSequence += 1;
  const sourceRevision = ++ctx.specularEnvironmentRevision;
  try {
    const yaw = normalizeTerraEnvironmentYawRadians(ctx.diffuseHdrYaw.valueAsNumber);
    ctx.diffuseHdrYaw.value = String(yaw);
    if (ctx.specularIblToggle.checked && state.viewerDiffuseHdrBytes) {
      void ctx.prepareViewerSpecularEnvironment(
        state.viewerDiffuseHdrBytes,
        state.viewerDiffuseEnvironmentSourceName,
        sourceRevision,
        yaw,
      );
      ctx.diffuseHdrStatus.textContent = 'Preparing yaw ' + yaw.toFixed(3) + ' in the bounded Worker; previous complete environment remains active.';
      return;
    }
    ctx.cancelViewerSpecularRequest();
    if (ctx.specularIblToggle.checked && !state.viewerDiffuseHdrBytes) {
      disposeViewerSpecularEnvironment(ctx.activeSpecularEnvironment);
      ctx.activeSpecularEnvironment = undefined;
      ctx.activeSpecularForFrame = undefined;
    }
    const environment = state.viewerDiffuseHdrBytes
      ? projectTerraRgbeDiffuseEnvironment(state.viewerDiffuseHdrBytes, {
          yawRadians: yaw,
          limits: { maxInputBytes: ctx.MAX_VIEWER_HDR_INPUT_BYTES, maxPixels: ctx.MAX_VIEWER_HDR_PIXELS },
        })
      : projectDiffuseEnvironmentSH(
          ctx.viewerDiffuseEnvironmentSource.linearRgb,
          ctx.viewerDiffuseEnvironmentSource.width,
          ctx.viewerDiffuseEnvironmentSource.height,
          { yawRadians: yaw },
        );
    const coefficients = packDiffuseEnvironmentSHForGpu(environment);
    useDiffuseEnvironment(coefficients, state.viewerDiffuseEnvironmentLabel, state.viewerDiffuseHdrBytes, yaw, state.viewerDiffuseEnvironmentSourceName);
  } catch (error) {
    ctx.diffuseHdrYaw.value = String(state.viewerDiffuseEnvironmentYaw);
    ctx.diffuseHdrStatus.textContent = 'Yaw update failed: ' +
      (error instanceof Error ? error.message : String(error)) + ' · kept ' + state.viewerDiffuseEnvironmentLabel + '.';
  }
}


return { state, writeDiffuseIblUniforms, updateDiffuseIblUi, applyLocalDiffuseHdr, loadLocalDiffuseHdr,
  generatedDiffuseHdrFixture, resetDiffuseHdrEnvironment, reprojectDiffuseEnvironmentForYaw };
}
