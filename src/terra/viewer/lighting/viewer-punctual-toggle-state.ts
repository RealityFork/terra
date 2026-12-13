/**
 * UI state for the imported punctual-light toggle after an async renderer candidate commits.
 * Unlit scenes cannot use the single direct-PBR route, so a late candidate result
 * must not re-enable the control or overwrite its unavailable explanation.
 */
export interface ViewerPunctualToggleCandidateState {
  readonly sceneHasUnlitMaterials: boolean;
  readonly rendererError?: string;
  readonly controllerReason?: string;
}

export interface ViewerPunctualToggleUiState {
  readonly checked: false;
  readonly disabled: boolean;
  readonly status: string;
}

export function resolveViewerPunctualToggleUiState(
  candidate: ViewerPunctualToggleCandidateState,
): ViewerPunctualToggleUiState {
  if (!candidate || typeof candidate !== 'object' ||
      typeof candidate.sceneHasUnlitMaterials !== 'boolean' ||
      (candidate.rendererError !== undefined && typeof candidate.rendererError !== 'string') ||
      (candidate.controllerReason !== undefined && typeof candidate.controllerReason !== 'string')) {
    throw new TypeError('punctual toggle candidate state is malformed');
  }

  if (candidate.sceneHasUnlitMaterials) {
    return {
      checked: false,
      disabled: true,
      status: 'Unavailable · imported direct PBR is disabled for scenes containing KHR_materials_unlit.',
    };
  }

  if (candidate.rendererError) {
    return {
      checked: false,
      disabled: false,
      status: 'Fallback · direct PBR pipeline unavailable: ' + candidate.rendererError,
    };
  }

  if (candidate.controllerReason) {
    return {
      checked: false,
      disabled: false,
      status: 'Fallback · ' + candidate.controllerReason,
    };
  }

  return {
    checked: false,
    disabled: false,
    status: 'Ready · imported punctual lights are disabled by default.',
  };
}
