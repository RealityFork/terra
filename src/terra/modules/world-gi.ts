import type { FrameContext, Module, ModuleHandle, TaskHandle } from '../runtime/types.ts';
import type { TerraStaticGlbRenderer, TerraWorldSurfaceGiOptions } from '../renderer/static/static-glb-renderer.ts';

/** One lighting job at a time, with a key chosen by the world/application. */
export function createTerraWorldGiModule(options: {
  readonly id?: string;
  readonly requires?: readonly ModuleHandle[];
  readonly renderer: Pick<TerraStaticGlbRenderer, 'bakeWorldSurfaceGi' | 'clearWorldSurfaceGi'>;
  request(frame: FrameContext): { readonly key: string; readonly bake: Omit<TerraWorldSurfaceGiOptions, 'signal'> } | undefined;
  onError?(error: unknown): void;
}): Module {
  return {
    id: options.id ?? 'world-gi',
    requires: options.requires,
    install({ scope, system }) {
      let wantedKey: string | undefined;
      let attempted: string | undefined;
      let pending: TaskHandle | undefined;
      let busy = false;
      scope.own(() => options.renderer.clearWorldSurfaceGi(), release => release());
      system({ id: 'update', phase: 'frame', run(frame) {
        const next = options.request(frame);
        if (next?.key !== wantedKey) {
          pending?.cancel();
          pending = undefined;
          attempted = undefined;
          wantedKey = next?.key;
          if (!next) options.renderer.clearWorldSurfaceGi();
        }
        if (next && !busy && attempted !== next.key) {
          attempted = next.key;
          pending = scope.task({
            async run(signal) {
              busy = true;
              try { return await options.renderer.bakeWorldSurfaceGi({ keepPrevious: true, ...next.bake, signal }); }
              finally { busy = false; }
            },
            apply() { return undefined; },
            release() {},
            onError(error) { options.onError?.(error); return undefined; },
          });
        }
        return undefined;
      } });
      return undefined;
    },
  };
}
