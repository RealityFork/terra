# Build a small 3D game

**Outcome** — A start, play, win/lose and restart loop in one arena. Use the [gameplay recipe](../recipes/gameplay.md) for the authoritative state, fixed step and session lifecycle.

1. Get one controllable actor moving on a plane. Create an app and a child session scope. Keep the input and renderer at application scope when they are shared across restarts.
2. Place arena collision and the player. For static triangle collision and a capsule use the character API. For simulated bodies use the physics step integration with an application-owned backend. Give each transform one authority.
3. Put movement, overlap tests and win/loss rules in fixed simulation. Use ordinary state for a few objects. Choose Terra ECS when the same systems update many entities. Queue structural edits through the session, and bridge derived transforms to render in extract.
4. Add feedback through confirmed gameplay events. Use the [VFX recipe](../recipes/vfx.md) for the hit and victory cues. Play the complete loop twice. Restart by disposing the old session and building a new one.

For a playable arena, connect [walk and jump](../recipes/game-systems.md#walk-and-jump-on-a-mesh), [enemy waves](../recipes/game-systems.md#spawn-a-wave-and-separate-its-neighbors), [confirmed defeats](../recipes/game-systems.md#turn-a-hit-into-one-defeat) and [fragments](../recipes/effect-patterns.md#turn-a-knockout-into-fragments) in that order. Prove the defeat counter headlessly before drawing its effect.

**Done when** — A headless fixed-step check reaches the intended state. Browser movement feels consistent at two frame rates. Restart resets timers and entities, and resources and listeners from the old session are released.

## Play a round

Copy [pickup-game.ts](../code/pickup-game.ts) and [rigid-group.ts](../code/rigid-group.ts) together. The standalone entry creates one App and a four-draw mixed-scene renderer. Give `canvas` explicit CSS dimensions and use a focused game view with keyboard input.

```ts
import { startPickupGame } from './pickup-game.js';

const game = await startPickupGame(canvas, window,
  score => { label.textContent = 'Score ' + score; }, console.error);
```

Hold D to collect two orbs in sequence. They stack above the player. Use WASD to move, Space to jump, or walk off either side to lose. Read `game.read().status` for the outcome. Invoke `game.restart()` from a UI event between frames. The round replaces its input, controller and score while retaining GPU groups and the App clock.

Await `game.dispose()` before reusing the canvas. For deterministic checks call `mountPickupGame` with a borrowed renderer and drive the stopped App with `game.app.step(seconds)`. Compare 30 steps of 1/30 with 120 of 1/120. Both runs should publish scores 1 and 2 exactly once and finish at the same feet position. The example steps the controller directly inside fixed. Installing the [character module](../code/keyboard-character.ts) for the same player would move it twice.
