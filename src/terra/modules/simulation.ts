import type { AnimationPlayer } from '../animation/animation-player.ts';
import type { FrameContext, Module, ModuleHandle } from '../runtime/types.ts';

/** The application owns the physics world and any GPU-independent transform extraction. */
export function createPhysicsModule(options: {
  readonly id?: string;
  readonly requires?: readonly ModuleHandle[];
  step(fixedDt: number): undefined;
  extract?(frame: FrameContext): undefined;
}): Module {
  return {
    id: options.id ?? 'physics', requires: options.requires,
    install({ system }) {
      system({ id: 'step', phase: 'fixed', run: frame => options.step(frame.fixedDt) });
      if (options.extract) system({ id: 'transforms', phase: 'extract', run: options.extract });
      return undefined;
    },
  };
}

/** Samples borrowed Terra players using the application clock. */
export function createAnimationModule(options: {
  readonly id?: string;
  readonly requires?: readonly ModuleHandle[];
  readonly players: () => Iterable<Pick<AnimationPlayer, 'update'>>;
  readonly time?: (frame: FrameContext) => number;
}): Module {
  return {
    id: options.id ?? 'animation', requires: options.requires,
    install({ system }) {
      system({
        id: 'sample', phase: 'frame',
        run(frame) {
          const time = options.time?.(frame) ?? frame.simulationTime;
          for (const player of options.players()) player.update(time);
          return undefined;
        },
      });
      return undefined;
    },
  };
}
