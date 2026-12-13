import { terraToneMapShader } from '../../postprocess/tone-map-shader.ts';
import { createViewerEdgeAaController, type ViewerEdgeAaController } from './viewer-edge-aa-controller.ts';

export interface ViewerPostprocessResourceContext {
  device(): GPUDevice | undefined;
  isCurrent(device: GPUDevice): boolean;
  readonly toggle: Pick<HTMLInputElement, 'checked' | 'disabled'>;
  readonly status: Pick<HTMLElement, 'textContent'>;
  invalidateResize(): void;
}
export interface ViewerPostprocessResourceFactories {
  createEdgeAa?: typeof createViewerEdgeAaController;
}

/** Owns tone-map pipeline publication and the optional edge-AA controller. */
export function createViewerPostprocessResourceOwner(context: ViewerPostprocessResourceContext, factories: ViewerPostprocessResourceFactories = {}) {
  let toneMapLayout: GPUBindGroupLayout | undefined;
  let toneMapPipeline: GPURenderPipeline | undefined;
  let edgeAa: ViewerEdgeAaController | undefined;
  let revision = 0, toneGeneration = 0, disposed = false;

  function syncStatus(prefix?: string): void {
    if (!edgeAa) { context.status.textContent = prefix ?? 'Unavailable · direct tone-map path.'; return; }
    const suffix = edgeAa.error instanceof Error ? ` · ${edgeAa.error.message}` : '';
    const labels: Record<ViewerEdgeAaController['status'], string> = {
      disabled: 'Disabled · direct tone-map path.',
      preparing: 'Preparing size-matched LDR resources · direct tone-map fallback this frame.',
      ready: 'Enabled · edge pass after tone mapping.',
      fallback: 'Requested, using direct tone-map fallback.',
      'device-lost': 'Unavailable after WebGPU device loss.',
      disposed: 'Unavailable · direct tone-map path.',
    };
    context.status.textContent = (prefix ?? labels[edgeAa.status]) + suffix;
  }
  function initializeEdgeAa(device: GPUDevice, width: number, height: number, format: GPUTextureFormat): void {
    if (disposed || !context.isCurrent(device)) return;
    try {
      const candidate = (factories.createEdgeAa ?? createViewerEdgeAaController)(device, {
        width, height, colorSpace: 'srgb', sourceFormat: format as 'rgba8unorm' | 'bgra8unorm',
        outputFormat: format as 'rgba8unorm' | 'bgra8unorm',
      });
      if (disposed || !context.isCurrent(device)) { candidate.dispose(); return; }
      edgeAa?.dispose(); edgeAa = candidate;
      context.toggle.disabled = false;
      syncStatus();
    } catch (error) {
      edgeAa = undefined;
      context.toggle.checked = false; context.toggle.disabled = true;
      syncStatus(`Unavailable on this canvas format: ${error instanceof Error ? error.message : String(error)}`);
    }
  }
  async function bootstrapToneMap(device: GPUDevice, format: GPUTextureFormat): Promise<boolean> {
    if (disposed || !context.isCurrent(device)) return false;
    const generation = ++toneGeneration;
    const layout = device.createBindGroupLayout({
      label: 'Terra linear HDR tone-map input',
      entries: [{ binding: 0, visibility: GPUShaderStage.FRAGMENT,
        texture: { sampleType: 'unfilterable-float', viewDimension: '2d' } }],
    });
    const shader = device.createShaderModule({ label: 'Terra final HDR tone-map shader', code: terraToneMapShader });
    const compilation = await shader.getCompilationInfo();
    if (disposed || generation !== toneGeneration || !context.isCurrent(device)) return false;
    const errors = compilation.messages.filter(message => message.type === 'error')
      .map(message => `line ${message.lineNum}: ${message.message}`);
    if (errors.length) throw new Error(`Tone-map WGSL compilation failed:\n${errors.join('\n')}`);
    const pipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [layout] });
    device.pushErrorScope('validation');
    let pipeline: GPURenderPipeline | undefined, creationError: unknown;
    try {
      pipeline = device.createRenderPipeline({
        label: 'Terra final HDR tone-map pipeline', layout: pipelineLayout,
        vertex: { module: shader, entryPoint: 'fullscreenVertex' },
        fragment: { module: shader, entryPoint: 'toneMapFragment', targets: [{ format }] },
        primitive: { topology: 'triangle-list', cullMode: 'none' },
      });
    } catch (error) { creationError = error; }
    const validationError = await device.popErrorScope();
    if (disposed || generation !== toneGeneration || !context.isCurrent(device)) return false;
    if (creationError) throw creationError;
    if (validationError) throw new Error(`Unable to create tone-map pipeline: ${validationError.message}`);
    if (!pipeline) throw new Error('Unable to create tone-map pipeline.');
    toneMapLayout = layout; toneMapPipeline = pipeline;
    return true;
  }
  function makeToneMapBindGroup(view: GPUTextureView, label: string): GPUBindGroup {
    const device = context.device();
    if (!device || !toneMapLayout || !context.isCurrent(device)) throw new Error('Tone-map resources are not initialized.');
    return device.createBindGroup({ label, layout: toneMapLayout, entries: [{ binding: 0, resource: view }] });
  }
  function setEdgeAaEnabled(): void {
    context.invalidateResize();
    const controller = edgeAa;
    if (!controller) { context.toggle.checked = false; syncStatus('Unavailable · direct tone-map path.'); return; }
    const request = ++revision;
    const current = () => !disposed && request === revision && controller === edgeAa;
    if (!context.toggle.checked) {
      void controller.setEnabled(false).then(() => { if (current()) syncStatus(); }).catch(error => {
        if (current()) syncStatus(`Disabled; cleanup reported: ${error instanceof Error ? error.message : String(error)}`);
      });
      syncStatus(); return;
    }
    syncStatus('Preparing LDR edge-AA resources · direct tone-map fallback this frame.');
    void controller.setEnabled(true).then(ready => {
      if (!current()) return;
      syncStatus(ready ? undefined : 'Requested, using direct tone-map fallback.');
    }).catch(error => {
      if (!current()) return;
      context.toggle.checked = false;
      void controller.setEnabled(false);
      syncStatus(`Could not enable edge AA; direct tone-map path restored: ${error instanceof Error ? error.message : String(error)}`);
    });
  }
  function release(): void {
    revision++; toneGeneration++; context.invalidateResize();
    const previous = edgeAa; edgeAa = undefined;
    toneMapPipeline = undefined; toneMapLayout = undefined;
    try { previous?.dispose(); } catch { /* independent cleanup continues */ }
  }
  return { initializeEdgeAa, bootstrapToneMap, makeToneMapBindGroup, syncStatus, setEdgeAaEnabled,
    release, dispose() { disposed = true; release(); },
    get toneMapPipeline() { return toneMapPipeline; }, get edgeAa() { return edgeAa; } };
}
