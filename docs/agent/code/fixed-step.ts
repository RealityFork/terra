import { createApp } from '@realityfork/terra/runtime';
import { createTerraEcsWorld, defineTerraComponent } from '@realityfork/terra/ecs';

export function runFixedStepSessions(): readonly number[] {
  const app = createApp({ fixedStep: 0.025 });
  const distance = defineTerraComponent<number>('distance');

  function playRound(): number {
    const session = app.root.child('round');
    const world = session.own(createTerraEcsWorld(), value => value.dispose());
    const actor = world.createEntity();
    world.set(actor, distance, 0);
    app.use({
      id: 'locomotion',
      install({ system }) {
        system({
          id: 'advance',
          phase: 'fixed',
          run({ fixedDt }) {
            world.set(actor, distance, (world.get(actor, distance) ?? 0) + 4 * fixedDt);
          },
        });
      },
    }, { scope: session });

    try {
      app.step(0.05);
      return world.get(actor, distance) ?? 0;
    } finally {
      session.dispose();
    }
  }

  try {
    return [playRound(), playRound()];
  } finally {
    app.dispose();
  }
}
