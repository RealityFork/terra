import { bootstrapViewerMainPipelines, type ViewerFourPipelines, type ViewerMainPipelineFactory, type ViewerSpecularPipelineSet } from './viewer-main-pipeline-bootstrap.ts';
import { bootstrapViewerAuxiliaryPipelines, type ViewerSsaoPipelineVariants } from './viewer-auxiliary-pipeline-bootstrap.ts';
import type { ViewerPbrUv1PipelineVariants, ViewerNormalOcclusionPipelineVariants } from './viewer-pipeline-factory.ts';

export interface ViewerPipelinePublicationState {
  base?: ViewerFourPipelines;
  pbrUv1?: ViewerPbrUv1PipelineVariants;
  normalOcclusion?: ViewerNormalOcclusionPipelineVariants;
  specular?: ViewerSpecularPipelineSet;
  directionalShadow?: ViewerFourPipelines;
  ssao?: ViewerSsaoPipelineVariants;
  transparent?: ViewerFourPipelines;
  skinning?: ViewerFourPipelines;
  skinningPnt?: ViewerFourPipelines;
  pbrUv1UnavailableReason: string;
  normalOcclusionUnavailableReason: string;
  directionalShadowUnavailable: string;
}
type Toggle = Pick<HTMLInputElement, 'checked' | 'disabled'>;
type Status = Pick<HTMLElement, 'textContent'>;
export interface ViewerPipelinePublicationContext {
  readonly device: GPUDevice;
  readonly format: GPUTextureFormat;
  readonly factory: ViewerMainPipelineFactory;
  readonly controls: {
    readonly pbrUv1: Toggle; readonly pbrUv1Status: Status;
    readonly normalOcclusion: Toggle; readonly normalOcclusionStatus: Status;
    readonly specular: Toggle; readonly specularStatus: Status;
    readonly shadowStatus: Status; readonly ssao: Toggle; readonly ssaoStatus: Status;
    readonly skinning: Toggle; readonly skinningStatus: Status;
  };
  isCurrent(): boolean;
  specularAvailable(): boolean;
  hasDiffuseEnvironment(): boolean;
  canEnableSpecular(): boolean;
  /** Starts or releases the existing specular worker; pipeline ownership stays here. */
  setSpecularWorker(enabled: boolean): void;
}
const reason = (error: unknown) => error instanceof Error ? error.message : String(error);

/** Publishes prepared variants; GPU pipelines are borrowed handles with device lifetime. */
export function createViewerPipelinePublicationOwner(context: ViewerPipelinePublicationContext) {
  const state: ViewerPipelinePublicationState = {
    pbrUv1UnavailableReason: '', normalOcclusionUnavailableReason: '', directionalShadowUnavailable: '',
  };
  let generation = 0;
  let disposed = false;
  const current = (epoch: number) => !disposed && generation === epoch && context.isCurrent();

  async function bootstrapMain(): Promise<boolean> {
    if (disposed || !context.isCurrent()) return false;
    const epoch = ++generation;
    const ui = context.controls;
    return bootstrapViewerMainPipelines({
      device: context.device, format: context.format, factory: context.factory,
      specularAvailable: context.specularAvailable(), isCurrent: () => current(epoch),
      setBase: value => { state.base = value; },
      setPbrUv1: (value, error) => {
        state.pbrUv1 = value;
        state.pbrUv1UnavailableReason = value ? '' : reason(error);
        ui.pbrUv1.disabled = !value;
        ui.pbrUv1Status.textContent = value
          ? 'Ready · four direct OPAQUE pipeline variants; scene mode gates apply.'
          : 'Unavailable · ' + state.pbrUv1UnavailableReason;
      },
      setNormalOcclusion: (value, error) => {
        state.normalOcclusion = value;
        state.normalOcclusionUnavailableReason = value ? '' : reason(error);
        ui.normalOcclusion.disabled = !value;
        ui.normalOcclusionStatus.textContent = value
          ? 'Ready · direct OPAQUE PBR, 224-byte material ABI.'
          : 'Unavailable · ' + state.normalOcclusionUnavailableReason;
      },
      setSpecular: (value, error) => {
        state.specular = value;
        context.setSpecularWorker(!!value);
        if (value) {
          ui.specular.disabled = !context.canEnableSpecular();
          ui.specularStatus.textContent = context.hasDiffuseEnvironment()
            ? 'Ready · enable specular IBL to prepare the current HDR environment.'
            : 'Ready · load a Radiance HDR environment first.';
        } else {
          ui.specular.disabled = true;
          ui.specularStatus.textContent = 'Unavailable; baseline rendering continues: ' + reason(error);
        }
      },
      setDirectionalShadow: (value, error) => {
        state.directionalShadow = value;
        if (!value) {
          state.directionalShadowUnavailable = 'Directional-shadow shader unavailable: ' + reason(error);
          ui.shadowStatus.textContent = state.directionalShadowUnavailable;
        }
      },
    });
  }
  async function bootstrapAuxiliary(): Promise<boolean> {
    if (disposed || !context.isCurrent()) return false;
    const epoch = generation;
    const ui = context.controls;
    return bootstrapViewerAuxiliaryPipelines({
      device: context.device, format: context.format, createPipeline: context.factory.createPipeline,
      isCurrent: () => current(epoch),
      setSsao: (value, error) => {
        state.ssao = value;
        if (!value) {
          ui.ssao.disabled = true;
          ui.ssaoStatus.textContent = 'SSAO unavailable: ' + reason(error);
        }
      },
      setTransparent: value => { state.transparent = value; },
      setSkinning: (value, error) => {
        state.skinning = value;
        ui.skinning.disabled = !value;
        if (value) ui.skinningStatus.textContent = 'Ready · skinned GLBs are rejected unless opt-in is enabled.';
        else {
          ui.skinning.checked = false;
          ui.skinningStatus.textContent = 'GPU skinning unavailable: ' + reason(error);
        }
      },
      setSkinningPnt: (value, error) => {
        state.skinningPnt = value;
        if (!value) ui.skinningStatus.textContent = 'GPU PNT normal-map path unavailable: ' + reason(error);
      },
    });
  }
  function invalidate(): void {
    ++generation;
    state.base = undefined; state.pbrUv1 = undefined; state.normalOcclusion = undefined;
    state.specular = undefined; state.directionalShadow = undefined; state.ssao = undefined;
    state.transparent = undefined; state.skinning = undefined; state.skinningPnt = undefined;
  }
  return { state, bootstrapMain, bootstrapAuxiliary, invalidate, dispose() { invalidate(); disposed = true; } };
}
