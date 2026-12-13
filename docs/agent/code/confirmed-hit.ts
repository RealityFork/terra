import { defineTerraComponent, type TerraEntity, type TerraEcsWorld } from '@realityfork/terra/ecs';
import type { App, Scope } from '@realityfork/terra/runtime';

export const health = defineTerraComponent<number>('health');
type Position = readonly [number, number, number];

/** The session owns the command and event. Effects can still play after the victim despawns. */
export function createDamage(app: App, session: Scope, world: TerraEcsWorld) {
  const knockouts = app.channel<{ position: Position }>(session, 'frame');
  function hit(target: TerraEntity, damage: number, at: Position) {
    if (!Number.isFinite(damage) || damage <= 0) throw new RangeError('Expected positive damage');
    const position: Position = [at[0], at[1], at[2]];
    app.command(session, () => {
      if (!world.isAlive(target)) return;
      const hp = world.get(target, health);
      if (hp === undefined) return;
      if (hp > damage) {
        world.set(target, health, hp - damage);
        return;
      }
      world.destroyEntity(target);
      knockouts.publish({ position });
    });
  }
  return { hit, knockouts };
}
