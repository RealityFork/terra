import assert from 'node:assert/strict';
import { createApp } from '@realityfork/terra/runtime';
import { createTerraEcsWorld } from '@realityfork/terra/ecs';
import { createTerraCharacterController, createTerraStaticCollision } from '@realityfork/terra';
import { createDamage, health } from './agent-output/confirmed-hit.js';
import { attachKeyboardCharacter } from './agent-output/keyboard-character.js';

const app = createApp({ fixedStep: 0.025 });
try {
  const scope = app.root.child('arena');
  const world = scope.own(createTerraEcsWorld(), value => value.dispose());
  const { hit, knockouts } = createDamage(app, scope, world);
  const defeats = [];
  knockouts.subscribe(scope, ({ position }) => { defeats.push(position); });
  const actor = world.createEntity();
  world.set(actor, health, 2);
  const location = [1, 2, 3];
  hit(actor, 2, location);
  hit(actor, 2, location);
  location[0] = 99;
  app.step(0.025);
  assert.deepEqual(defeats, [[1, 2, 3]]);
  assert.ok(!world.isAlive(actor));

  const replacement = world.createEntity();
  world.set(replacement, health, 10);
  assert.equal(actor.index, replacement.index);
  hit(actor, 100, location);
  app.step(0.025);
  assert.equal(world.get(replacement, health), 10);
  assert.equal(defeats.length, 1);

  const collision = createTerraStaticCollision(
    [-8,0,-8, 8,0,-8, 8,0,8, -8,0,8], [0,1,2, 0,2,3]);
  const player = createTerraCharacterController({ feet: [0,0,0], collision });
  const target = new EventTarget();
  const controls = attachKeyboardCharacter(app, scope, target, player);
  app.step(0.025);
  assert.ok(player.state.grounded);
  target.dispatchEvent(Object.assign(new Event('keydown'), { code: 'KeyD' }));
  target.dispatchEvent(Object.assign(new Event('keydown'), { code: 'Space' }));
  app.step(0.05);
  const airborne = player.state.feet;
  assert.ok(airborne[0] > 0 && airborne[1] > 0);
  target.dispatchEvent(new Event('blur'));
  app.step(0.025);
  assert.equal(player.state.feet[0], airborne[0]);
  controls.dispose();
  const retired = player.state.feet;
  target.dispatchEvent(Object.assign(new Event('keydown'), { code: 'KeyD' }));
  app.step(0.05);
  assert.deepEqual(player.state.feet, retired);
  console.log('PASS agent recipes: duplicate hits, recycled entity, input, jump, blur and teardown');
} finally {
  app.dispose();
}
