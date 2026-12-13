import type { FrameContext, Module, ModuleHandle } from '../runtime/types.ts';
import type { TerraStaticGlbRenderer, TerraStaticGlbRendererDirectFrameOptions, TerraStaticGlbRendererFrame } from '../renderer/static/static-glb-renderer.ts';

interface RenderModuleDependencies {
  readonly requires?: readonly ModuleHandle[];
  readonly id?: string;
}

interface RenderModuleOptions<T> extends RenderModuleDependencies {
  readonly cameraFrame: (frame: FrameContext) => T;
  readonly lighting?: () => TerraStaticGlbRendererDirectFrameOptions;
}

function createRenderAdapter<T>(
  options: RenderModuleDependencies,
  prepare: (frame: FrameContext) => T,
  draw: (frame: T) => void,
): Module {
  return {
    id: options.id ?? 'render',
    requires: options.requires,
    install({ system }) {
      let prepared: T;
      system({ id: 'prepare', phase: 'extract', run(context) {
        prepared = prepare(context);
        return undefined;
      } });
      system({ id: 'draw', phase: 'render', run() {
        draw(prepared);
        return undefined;
      } });
      return undefined;
    },
  };
}

function createSingleRenderAdapter<T>(
  options: RenderModuleOptions<T>, draw: (frame: T, options?: TerraStaticGlbRendererDirectFrameOptions) => void,
): Module {
  return createRenderAdapter(options,
    frame => ({ frame: options.cameraFrame(frame), options: options.lighting?.() }),
    prepared => draw(prepared.frame, prepared.options));
}

export interface TerraRenderModuleOptions extends RenderModuleOptions<TerraStaticGlbRendererFrame> {
  readonly renderer: Pick<TerraStaticGlbRenderer, 'render'>;
}

export interface TerraRenderSubmission {
  readonly frame: TerraStaticGlbRendererFrame;
  readonly options?: TerraStaticGlbRendererDirectFrameOptions;
}

export interface TerraRenderBatchModuleOptions extends RenderModuleDependencies {
  readonly renderer: Pick<TerraStaticGlbRenderer, 'render'>;
  /** Extract submissions in dependency order, such as a portrait texture followed by the main image. */
  readonly submissions: (frame: FrameContext) => readonly TerraRenderSubmission[];
}

/** Borrows the renderer. Its owner initializes and disposes it. */
export function createTerraRenderModule(options: TerraRenderModuleOptions | TerraRenderBatchModuleOptions): Module {
  if ('submissions' in options) {
    return createRenderAdapter(options, frame => [...options.submissions(frame)], submissions => {
      for (const { frame, options: drawOptions } of submissions) options.renderer.render(frame, drawOptions);
    });
  }
  return createSingleRenderAdapter(options, (frame, lighting) => options.renderer.render(frame, lighting));
}

export interface TerraWorldRenderModuleOptions extends RenderModuleOptions<Parameters<TerraStaticGlbRenderer['renderWorldWithGpuLod']>[0]> {
  readonly renderer: Pick<TerraStaticGlbRenderer, 'renderWorldWithGpuLod'>;
}

export function createTerraWorldRenderModule(options: TerraWorldRenderModuleOptions): Module {
  return createSingleRenderAdapter(options, (frame, lighting) => options.renderer.renderWorldWithGpuLod(frame, lighting));
}
