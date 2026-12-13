import { prepareViewerPunctualScene, type ViewerPunctualScenePreparationInput } from './viewer-punctual-scene-preparation.ts';
import { resolveViewerPunctualToggleUiState } from './viewer-punctual-toggle-state.ts';

type Ready = Extract<Awaited<ReturnType<typeof prepareViewerPunctualScene>>, { state: 'ready' }>;
export interface ViewerPunctualSceneActivationContext {
  readonly hasExtension: boolean;
  readonly device: GPUDevice;
  readonly fileBytes: ArrayBuffer;
  readonly sceneIndex: number | null;
  readonly drawItems: ViewerPunctualScenePreparationInput['drawItems'];
  readonly materialLayout: GPUBindGroupLayout | undefined;
  readonly modelLayout: GPUBindGroupLayout | undefined;
  readonly format: GPUTextureFormat;
  readonly sceneHasUnlitMaterials: boolean;
  readonly isCurrentRequest: () => boolean;
  readonly isCurrentDevice: () => boolean;
  /** Takes ownership synchronously; caller is responsible for subsequent cleanup. */
  installOwners(owners: ReturnType<Ready['transferOwnership']>, mirrored: boolean): void;
  releaseShadow(status: string): void;
  readonly lightToggle: HTMLInputElement;
  readonly lightStatus: HTMLElement;
  readonly shadowToggle: HTMLInputElement;
  readonly shadowSource: HTMLSelectElement;
  readonly shadowStatus: HTMLElement;
  readonly prepare?: typeof prepareViewerPunctualScene;
}

/** Prepare and atomically transfer the punctual candidate for the current scene. */
export async function activateViewerPunctualScene(context: ViewerPunctualSceneActivationContext): Promise<void> {
  const current = () => context.isCurrentRequest() && context.isCurrentDevice();
  if (!context.hasExtension) {
    context.lightToggle.checked = false;
    context.lightToggle.disabled = true;
    context.lightStatus.textContent = 'Unavailable · this GLB has no KHR_lights_punctual extension.';
    return;
  }
  let candidate: Ready | undefined;
  let transferred = false;
  try {
    if (!context.materialLayout || !context.modelLayout) throw new Error('Viewer material/model layouts are unavailable.');
    const prepared = await (context.prepare ?? prepareViewerPunctualScene)({
      device: context.device, fileBytes: context.fileBytes, hasExtension: true,
      sceneIndex: context.sceneIndex, drawItems: context.drawItems,
      materialLayout: context.materialLayout, modelLayout: context.modelLayout,
      format: context.format, isCurrent: current,
    });
    if (prepared.state !== 'ready') return;
    candidate = prepared;
    if (!current()) return;
    const owners = candidate.transferOwnership();
    transferred = true;
    context.installOwners(owners, candidate.rendererMirrored);
    if (candidate.shadowError !== undefined) {
      context.releaseShadow('Unavailable · ' + candidate.shadowError);
    } else if (owners.shadowAdapter && owners.shadowPipelines) {
      context.shadowToggle.checked = false;
      const makeOption = (label: string, value: string) => {
        const option = context.shadowSource.ownerDocument.createElement('option');
        option.textContent = label;
        option.value = value;
        return option;
      };
      context.shadowSource.replaceChildren(makeOption('Select a point or spot source', ''));
      for (const source of owners.shadowAdapter.sources) {
        context.shadowSource.add(makeOption(source.name + ' · ' + source.kind + ' · node ' + source.nodeIndex, String(source.lightIndex)));
      }
      context.shadowSource.disabled = owners.shadowAdapter.sources.length === 0;
      context.shadowToggle.disabled = owners.shadowAdapter.sources.length === 0;
      context.shadowStatus.textContent = owners.shadowAdapter.sources.length === 0
        ? 'Unavailable · selected scene has no point or spot light nodes.'
        : 'Disabled · choose one point or spot source and enable its shadow map.';
    }
    const integration = owners.integration;
    const ui = resolveViewerPunctualToggleUiState({
      sceneHasUnlitMaterials: context.sceneHasUnlitMaterials,
      ...(integration.rendererError ? { rendererError: integration.rendererError } : {}),
      ...(integration.sceneController.reason ? { controllerReason: integration.sceneController.reason } : {}),
    });
    context.lightToggle.checked = ui.checked;
    context.lightToggle.disabled = ui.disabled;
    context.lightStatus.textContent = ui.status;
  } catch (error) {
    if (context.isCurrentRequest()) {
      context.lightToggle.checked = false;
      context.lightToggle.disabled = true;
      context.lightStatus.textContent = 'Unavailable · ' + (error instanceof Error ? error.message : String(error));
    }
  } finally {
    if (candidate && !transferred) await candidate.dispose();
  }
}
