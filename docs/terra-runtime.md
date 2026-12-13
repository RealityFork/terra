# Terra Runtime

Runtime is an optional TypeScript layer. It has no dependencies on WebGPU, ECS, DOM listeners or application services. A renderer can still be created and driven directly. The default automatic frame driver calls browser animation APIs only after `start()`. Use `step(seconds)` for headless applications and deterministic runners.

The package exposes `@realityfork/terra/runtime` for the application scheduler, `@realityfork/terra/render` for standalone rendering, and `@realityfork/terra/ecs` for Terra's ECS and its runtime bridge. Use the root entry for integrations such as `createTerraRenderModule` and `createTerraInstancePresentation`.

## Composition and ownership

```ts
import { createApp } from '@realityfork/terra/runtime';

const app = createApp({ fixedStep: 1 / 60 });
const session = app.root.child('session');
app.use(feature({ input, physics }), { scope: session });
app.start();
```

Each feature is a factory returning a module. Pass dependencies explicitly and use `requires` for lifetime constraints. Each module has its own scope. Installation registers systems synchronously. A failed registration or install closes the provisional scope and frees its resources. Register release callbacks with `scope.own`. A borrowed dependency retains its existing owner.

Use `app.defer(scope, operation)` to install or remove modules between frames. Use `app.command(target, operation)` for structural state changes in the active world. Command handlers run after collect, after each fixed tick and after frame. Each flush consumes a snapshot. A command already accepted by the target survives removal of its sender. Closing the target skips its queued commands.

`scope.task` runs asynchronous preparation with an abort signal. Its result remains owned by the task, including after application in collect. Cancel the task to release it, or let its scope close. A new task with the same key cancels the previous one. Late results are released exactly once. Release callbacks begin in reverse registration order. Async releases are observed for errors. Chain their completion explicitly if a downstream resource requires it. For example, wait for `world.settle()` after the world module has closed before disposing the renderer.

`app.channel(scope, phase)` queues typed events for the beginning of the chosen phase. Handlers have separate owning scopes. Fixed events wait for a fixed tick. An operation added during phase delivery remains queued for the next delivery.

## Modules

| API | Dependencies and state owner | Execution and cleanup |
| --- | --- | --- |
| `createKeyboardInput` | Borrows one event target. The module owns pressed keys and transitions. | Installs listeners on use, collects transitions in collect, consumes a fixed transition once. Scope removes listeners and clears state. |
| `createPhysicsModule` | Borrows a backend through a narrow step interface. The backend owns simulated body transforms. | Steps in fixed and optionally extracts derived transforms. The original owner disposes the backend. |
| `createTerraCharacterModule` | Borrows a kinematic character controller and an input callback. The controller owns the feet position, vertical speed and contact state. | Moves in fixed. Read its state from a camera or presentation adapter. Closing the module stops its updates. |
| `createAnimationModule` | Borrows Terra animation players. Player targets retain their existing scene owner. | Samples in frame. Pass a clock when a layer should keep animating during a simulation pause. |
| `createTerraRenderModule`, `createTerraWorldRenderModule` | Borrow the Terra renderer and a frame provider. | Capture frame data in extract, then submit in render. The direct adapter also accepts an ordered `submissions` list, for example a portrait render target followed by the main view with HUD sprites. The world variant uses the existing GPU LOD render entry point. |
| `createWorldStreamingModule` | Borrows the pack provider and renderer. Owns residency and region scopes. | Publishes prepared tile readiness in collect, chooses a coherent cut in extract, publishes it before drawing, and advances residency in retire. Install it before the draw module and declare it in the draw module's `requires`. |
| `createTerraWorldGiModule` | Borrows Terra's GI renderer and a revision-keyed request provider. | Schedules one scope-bound GI bake from frame. A new revision cancels stale work. The renderer publishes its completed GPU snapshot atomically. |
| `createTerraSceneInstancePresentation` | Borrows a mixed-scene renderer and its loaded assets. | Use it with the ECS module or flush after authored changes in extract. Release assets after removing their presentation instances. |
| `createPresentationBuffer` | Borrows a typed sink. The application owns the long-lived render entries. | Call `flush()` in extract. It coalesces dirty generations, validates the batch, then invokes the synchronous sink. Apply removals before new creates when a logical identifier is reused. |
| `createTerraEcsModule` | Optional `@realityfork/terra/ecs` entry. Borrows a Terra ECS world and a presentation buffer. | Simulates in fixed, allows structural operations through session commands, and extracts dirty entities only. Destruction drops the binding even if its slot is reused. Scope cleanup removes the bridge's render handles. |
| `createRegionStateStore` | Owned by the session. Stores cloned logical values and tombstones by stable IDs. | Restore authored records before attaching a region. Save game changes separately from renderer buffers, temporary handles, and HLOD. |

The world adapter queries independent source bounds for visual, GI, shadows, collision and simulation. A game can provide typed collision or simulation data through `WorldRegionAdapter<Prepared>`. Its loader prepares data asynchronously and `attach` publishes it in collect. The region scope owns instances, subscriptions and leases. `query(bounds, domain)` reports missing region IDs and never starts a load. Long-lived game objects and save data belong to the session.

### Streamed static collision

`createTerraWorldCollision(provider)` uses the same world pack provider and builds CPU triangle BVHs for the collision blocks. The renderer, camera and quality settings are optional for a simulation-only world.

```ts
const collision = createTerraWorldCollision(provider);
const world = createWorldStreamingModule({
  provider,
  regions: collision.adapter,
  residency: { maxCpuBytes: 32 * 1024 ** 2, maxGpuBytes: 0, maxConcurrentLoads: 2 },
  budget: { uploadBytes: 0, integrations: 2, loadStarts: 2 },
  sources: () => [{ id: 'player', bounds: physicsBounds(), domains: ['collision'], priority: 10 }],
});
app.use(world.module, { scope: session });

// In the fixed phase.
const ground = collision.raycast(world, { origin: playerPosition, direction: [0, -1, 0], maxDistance: 2 });
if (ground.complete && ground.hit) useGroundContact(ground.hit.point, ground.hit.normal);
```

A terminal catalog node references a `kind: 'collision'` block through `collision`. The node bounds cover the mesh in world coordinates. Encode tile-local Float32 positions and Uint32 triangle indices using `encodeTerraWorldCollisionMesh`. Use the returned `cpuBytes`, set `gpuBytes` and `uploadBytes` to zero, and fill the standard world pack byte range, origin and SHA-256 fields. An encoded empty mesh declares a region with no colliders. A block can contain up to 131,072 vertices and 65,536 triangles.

Ray hits report the pack resource ID, region ID, source triangle, world-space point and unit geometric normal facing the ray origin. Capsule sweeps also report the travel fraction, separating normal and oriented triangle normal. Check `complete` before using either query for movement. Missing collision blocks are reported in `missingRegions`.

### Character controller

Use `createTerraCharacterController` with `createTerraStaticCollision(positions, indices)` for a standalone mesh, or bind it to the world collision adapter as shown below. All functions are available from the package root. The capsule stands along +Y. `feet` is its bottom point and should start outside the collision mesh. Distances use world units and slope limits use radians.

```ts
import {
  createTerraCharacterController, createTerraCharacterModule,
  createTerraWorldCollision, createWorldStreamingModule,
  type TerraCharacterController,
} from '@realityfork/terra';

const collision = createTerraWorldCollision(provider);
let player: TerraCharacterController;
const world = createWorldStreamingModule({
  provider,
  regions: collision.adapter,
  residency: { maxCpuBytes: 32 * 1024 ** 2, maxGpuBytes: 0, maxConcurrentLoads: 2 },
  budget: { uploadBytes: 0, integrations: 2, loadStarts: 2 },
  sources: () => [player.streamingSource('player')],
});
player = createTerraCharacterController({
  feet: spawnPosition,
  collision: { sweepCapsule: sweep => collision.sweepCapsule(world, sweep) },
});
const worldModule = app.use(world.module, { scope: session });
app.use(createTerraCharacterModule({
  controller: player,
  requires: [worldModule],
  input: () => ({ movement: readWorldXAxisAndZAxis(), jump: consumeJumpPress() }),
}), { scope: session });
```

Read `player.state.feet` for presentation. Input uses a world-space XZ vector and an edge-triggered jump press. The controller slides on walls, checks head clearance when stepping, rejects slopes above the configured angle and follows nearby ground on descent. A successful step can move up to one extra capsule radius to reach the tread at low speeds.

`streamingSource()` requests the collision domain around the player. It includes the bounds of any movement blocked by missing tiles. While `waitingForCollision` is true the controller holds its last committed position and velocity. Once the world publishes those blocks, it resumes on the next fixed tick. Keep collision blocks for walkable regions available within the streaming budget. This controller handles static triangle meshes. Use a physics backend for dynamic rigid bodies and moving platforms.

### Streamed terrain

Create the terrain from the same provider passed to `createWorldStreamingModule`. The terrain reader and character collision share resident height tiles. The optional draw object owns a fixed vertex and index allocation and records into the normal Terra color/depth pass.

```ts
import {
  createTerraTerrain, createTerraTerrainDraw, createTerraTerrainModule,
  createTerraCharacterController, createWorldStreamingModule, createTerraRenderModule,
} from '@realityfork/terra';

const terrain = createTerraTerrain({
  provider, gridOrigin, spacing: 1, tileCells: 64, clipmapCells: 32,
});
const draw = app.root.own(
  createTerraTerrainDraw(renderer.device, { capacity: terrain.capacity }),
  value => value.dispose(),
);
const player = createTerraCharacterController({ feet: spawnPosition, collision: terrain.collision });

const world = createWorldStreamingModule({
  provider, terrain: terrain.adapter,
  residency: { maxCpuBytes: 64 * 1024 ** 2, maxGpuBytes: 0, maxConcurrentLoads: 4 },
  budget: { uploadBytes: 0, integrations: 3, loadStarts: 4 },
  sources: () => [
    ...terrain.streamingSources(cameraWorldPosition()),
    { ...player.streamingSource('player'), domains: ['terrain'] },
  ],
});
const worldHandle = app.use(world.module, { scope: session });
const terrainHandle = app.use(createTerraTerrainModule({
  terrain, target: draw, camera: cameraWorldPosition, requires: [worldHandle],
}), { scope: session });
app.use(createTerraRenderModule({
  renderer, cameraFrame, lighting: () => ({ terrain: draw }), requires: [terrainHandle],
}), { scope: session });
```

`cameraWorldPosition` returns double-precision world coordinates. `cameraFrame` can use the existing camera-relative convention with `worldOrigin`. For worlds that also draw streamed GLBs, pass the existing renderer options to the world module and use the same draw object with `renderWorldWithGpuLod`.

Each terrain node references a `kind: 'height'` pack block with `height`. A terrain-only node can omit `visual`. The root has a coarse height block. Each child height block has a parent block, and its grid spacing is `spacing * 2 ** level`. The block origin is its world-space XZ corner and the common Y reference. Use `encodeTerraHeightTile(tileCells, heights)` with row-major samples, X varying fastest, including the final row and column. Set GPU and upload charges to zero for the block. Node bounds contain the complete tile footprint and the height range. Shared borders and coincident parent/child samples use identical values.

Rendering uses coarser available tiles while detail loads. `heightAt` and `terrain.collision` use level-zero samples at a fixed precision. Author base tiles everywhere the player should be able to walk. Capsule sweeps report unavailable regions so the controller can hold position. The clipmap reuses CPU height samples across overlapping camera windows and uploads a mesh on a snapped window or height revision change. The GPU allocation is independent of map area. Terrain is a heightfield with sun shading and common scene depth. Use meshes for caves and overhangs.

## Data and diagnostics

Use seconds and radians. Ordinary objects, native ECS, physics, and state machines can coexist. Assign one owner to each mutable transform. Terra's existing scene graph handles parent transforms independently of scope lifetimes. Keep global coordinates as double-precision numbers and apply the renderer's existing camera-relative conversion at extraction or drawing.

Use `app.inspectSchedule()`, `app.inspectModules()`, and `scope.inspectResources()` for compact snapshots. A failed system stops the automatic driver, skips the remaining phases, and runs pending cleanup. Manual `step()` also reports and rethrows the structured error. Runtime does not roll back arbitrary game state mutations made before an exception.

## Examples

The three modes of `terra-runtime.html` use the streamed city assets.

- `?mode=render` loads an HLOD and calls the renderer directly.
- `?mode=objects` adds a regular camera controller and scoped keyboard input, with no ECS.
- `?mode=ecs` runs Terra ECS entities with streamed city geometry. The sample's presentation sink draws projected HUD markers on a separate canvas. A game can bind its own sink to native renderer instances.

The drone hangar uses Terra ECS for selection and marker animation. Its presentation sink publishes the selected portrait camera and the marker data. The direct render adapter submits both cameras in order.

Terra ECS has no external dependencies. It can also be used without Runtime.

```ts
import { createTerraEcsWorld, defineTerraComponent } from '@realityfork/terra/ecs';

const world = createTerraEcsWorld();
const Position = defineTerraComponent<{ x: number; y: number }>('position');
const drone = world.createEntity();
world.set(drone, Position, { x: 10, y: 20 });
for (const entity of world.query(Position)) {
  world.get(entity, Position)!.y += 1;
}
world.destroyEntity(drone);
world.dispose();
```

Handles carry a slot and generation and are valid only in their owning world. Query results are snapshots of handles. Mutable component values belong to application systems. A system that changes presentation data calls the ECS bridge's `markDirty` before extract.
