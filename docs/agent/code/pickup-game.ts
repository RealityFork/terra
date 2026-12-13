import {
  createKeyboardInput, createTerraCharacterController, createTerraRenderModule,
  createTerraStaticCollision,
} from '@realityfork/terra';
import {
  createTerraBox, createTerraPlane, createTerraSphere, createTerraStaticGlbRenderer, Node, terraOrbitPerspectiveFrame,
  type TerraStaticGlbRenderer,
} from '@realityfork/terra/render';
import { createApp } from '@realityfork/terra/runtime';
import { attachRigidGroup } from './rigid-group.js';

/** Borrow a mixed-scene renderer with four free draws. Start the returned app or step it manually. */
export async function mountPickupGame(
  renderer: TerraStaticGlbRenderer, canvas: Pick<HTMLCanvasElement, 'clientWidth' | 'clientHeight'>,
  target: EventTarget, onPickup: (score: number) => void, onError: (error: unknown) => void,
) {
  const app = createApp({ fixedStep: 1 / 60, onError });
  const floor = createTerraPlane({ width: 12, depth: 4 });
  const collision = createTerraStaticCollision(floor.positions, floor.indices);
  const avatar = new Node('avatar');
  const marks = [1.5, 4].map(x => ({ x, node: new Node('orb') }));
  const groups: Awaited<ReturnType<typeof attachRigidGroup>>[] = [];

  function playRound() {
    const session = app.root.child('round');
    const keys = createKeyboardInput(target);
    const keyboard = app.use(keys.module, { scope: session });
    const player = createTerraCharacterController({ collision, feet: [0, 0, 0], height: 1.2, radius: 0.3 });
    const picked = app.channel<number>(session, 'frame');
    picked.subscribe(session, score => { onPickup(score); });
    let score = 0;
    let status: 'playing' | 'won' | 'lost' = 'playing';

    app.use({
      id: 'round', requires: [keyboard],
      install({ system }) {
        system({ id: 'move-and-collect', phase: 'fixed', run({ fixedDt }) {
          if (status !== 'playing') return;
          const state = player.step(fixedDt, {
            movement: [keys.axis('KeyA', 'KeyD'), keys.axis('KeyW', 'KeyS')],
            jump: keys.consumeFixed().pressed.has('Space'),
          });
          const [x, y, z] = state.feet;
          if (y < -1.5) status = 'lost';
          if (state.grounded && Math.hypot(x - marks[score]!.x, z) <= 0.4) {
            picked.publish(++score);
            if (score === marks.length) status = 'won';
          }
        } });
        system({ id: 'pose', phase: 'extract', run() {
          const [x, y, z] = player.state.feet;
          avatar.setLocalTRS(x, y + 0.6, z, 0, 0, 0, 1);
          marks.forEach((mark, i) => {
            if (i < score) mark.node.setLocalTRS(x, y + 1.55 + i * 0.4, z, 0, 0, 0, 1, 0.7);
            else mark.node.setLocalTRS(mark.x, 0.35, 0, 0, 0, 0, 1);
          });
        } });
      },
    }, { scope: session });

    return { session, read: () => ({ status, score, player: player.state }) };
  }

  async function dispose() {
    app.dispose();
    for (const group of groups) await group.dispose();
  }

  try {
    groups.push(await attachRigidGroup(renderer, 'track', floor,
      { baseColorFactor: [0.18, 0.26, 0.36, 1] }, [new Node('floor')]));
    groups.push(await attachRigidGroup(renderer, 'player', createTerraBox({ width: 0.6, height: 1.2, depth: 0.6 }),
      { baseColorFactor: [0.12, 0.82, 0.72, 1] }, [avatar]));
    groups.push(await attachRigidGroup(renderer, 'orbs', createTerraSphere({ radius: 0.25 }),
      { baseColorFactor: [1, 0.55, 0.06, 1] }, marks.map(mark => mark.node)));

    app.use(createTerraRenderModule({
      renderer,
      cameraFrame() {
        const aspect = Math.max(1, canvas.clientWidth) / Math.max(1, canvas.clientHeight);
        const camera = terraOrbitPerspectiveFrame([0, 0.4, 0], 7, 0, 0.6, 12 / Math.min(1, aspect), aspect);
        return { viewProjectionMatrix: camera.clip, cameraPosition: camera.eye };
      },
      lighting: () => ({
        directLights: [{ kind: 'directional', light: { directionToLight: [0.5, 1, 0.4], irradiance: [3, 2.8, 2.5] } }],
      }),
    }));

    let round = playRound();
    return {
      app, dispose, read: () => round.read(),
      restart() {
        round.session.dispose();
        round = playRound();
      },
    };
  } catch (error) {
    await dispose();
    throw error;
  }
}

/** Standalone browser entry. Call restart from a UI event between frames. */
export async function startPickupGame(
  canvas: HTMLCanvasElement, target: EventTarget,
  onPickup: (score: number) => void, onError: (error: unknown) => void,
) {
  const renderer = await createTerraStaticGlbRenderer(canvas, {
    canvasSizing: 'css-pixels', directLighting: 'bounded',
    maxDrawCount: 4, mixedScene: { drawCapacity: 4, instancing: true },
  });
  let game: Awaited<ReturnType<typeof mountPickupGame>> | undefined;
  async function dispose() {
    try { await game?.dispose(); } finally { await renderer.dispose(); }
  }
  try {
    game = await mountPickupGame(renderer, canvas, target, onPickup, onError);
    game.app.start();
    return { read: game.read, restart: game.restart, dispose };
  } catch (error) {
    await dispose();
    throw error;
  }
}
