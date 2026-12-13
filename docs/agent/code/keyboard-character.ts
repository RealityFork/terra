import {
  createKeyboardInput, createTerraCharacterModule, type TerraCharacterController,
} from '@realityfork/terra';
import type { App, Scope } from '@realityfork/terra/runtime';

/** For one local player per App. The caller owns the controller and its collision data. */
export function attachKeyboardCharacter(
  app: App, session: Scope, target: EventTarget, controller: TerraCharacterController,
) {
  const controls = session.child('player-controls');
  try {
    const keys = createKeyboardInput(target);
    const keyboard = app.use(keys.module, { scope: controls });
    app.use(createTerraCharacterModule({
      controller,
      requires: [keyboard],
      input: () => ({
        movement: [keys.axis('KeyA', 'KeyD'), keys.axis('KeyW', 'KeyS')],
        jump: keys.consumeFixed().pressed.has('Space'),
      }),
    }), { scope: controls });
    return controls;
  } catch (error) {
    controls.dispose();
    throw error;
  }
}
