import { TerraEcsWorld, type TerraEntity } from '../ecs/ecs-world.ts';
import type { App, FrameContext, Module, Scope } from '../runtime/types.ts';
import type { RenderHandle, createPresentationBuffer } from './presentation.ts';

export { defineTerraComponent, TerraEcsWorld, type TerraComponent, type TerraEntity } from '../ecs/ecs-world.ts';

export function createTerraEcsWorld(): TerraEcsWorld {
  return new TerraEcsWorld();
}

/** Borrows the world. The module owns its presentation bindings and extraction scope. */
export function createTerraEcsModule<T extends object>(options: {
  readonly id?: string;
  readonly app: App;
  readonly session: Scope;
  readonly world: TerraEcsWorld;
  readonly simulate: (world: TerraEcsWorld, frame: FrameContext) => undefined;
  readonly presentation: Pick<ReturnType<typeof createPresentationBuffer<T>>, 'create' | 'update' | 'remove' | 'flush'>;
  readonly read: (world: TerraEcsWorld, entity: TerraEntity, frame: FrameContext) => T;
}) {
  let installed: Scope | undefined;
  const bindings = new Map<TerraEntity, { id: string; handle?: RenderHandle }>();
  const dirty = new Set<TerraEntity>();
  const removals = new Set<RenderHandle>();
  function ensureInstalled() {
    if (!installed || installed.closed) throw new Error('ECS bridge is not installed');
  }
  function unlink(entity: TerraEntity) {
    const binding = bindings.get(entity);
    if (binding?.handle) removals.add(binding.handle);
    bindings.delete(entity);
    dirty.delete(entity);
  }
  function publishRemovals() {
    for (const ref of removals) options.presentation.remove(ref);
    removals.clear();
  }

  const module: Module = {
    id: options.id ?? 'terra-ecs',
    install({ scope, system }) {
      if (installed) throw new Error('ECS bridge is already installed');
      const stop = options.world.onDestroy(unlink);
      installed = scope;
      scope.own(stop, dispose => dispose());
      scope.own(() => {
        for (const entity of bindings.keys()) unlink(entity);
        publishRemovals();
        installed = undefined;
        options.presentation.flush();
      }, release => release());
      system({ id: 'simulation', phase: 'fixed', run(frame) { return options.simulate(options.world, frame); } });
      system({ id: 'presentation', phase: 'extract', run(frame) {
        publishRemovals();
        for (const entity of dirty) {
          const binding = bindings.get(entity);
          if (!binding || !options.world.isAlive(entity)) continue;
          const state = options.read(options.world, entity, frame);
          if (binding.handle) options.presentation.update(binding.handle, state);
          else binding.handle = options.presentation.create(binding.id, state);
        }
        dirty.clear();
        options.presentation.flush();
        return undefined;
      } });
      return undefined;
    },
  };
  return {
    module,
    command(operation: (world: TerraEcsWorld) => undefined) {
      ensureInstalled();
      options.app.command(options.session, () => operation(options.world));
    },
    bind(entity: TerraEntity, presentationId: string) {
      ensureInstalled();
      if (!presentationId || !options.world.isAlive(entity) || bindings.has(entity)) {
        throw new Error('Invalid ECS presentation binding');
      }
      bindings.set(entity, { id: presentationId });
      dirty.add(entity);
    },
    markDirty(entity: TerraEntity) { if (bindings.has(entity)) dirty.add(entity); },
    unbind(entity: TerraEntity) {
      ensureInstalled();
      unlink(entity);
    },
    renderHandle(entity: TerraEntity) { return bindings.get(entity)?.handle; },
  };
}
