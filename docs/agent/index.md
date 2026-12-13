# Terra for coding agents

Start with [user requests and acceptance checks](scenarios.md). For a failure, use [symptoms and minimal reproductions](troubleshooting.md). For a new application, choose a [project plan](#project-plans). For one feature open its [recipe and skill](#task-map). For a change across several systems follow [terra-project](../../.agents/skills/terra-project/SKILL.md).

In an installed package the skills are under `dist/agent-kit/.agents/skills/`. Open the relevant `SKILL.md` directly if the host only discovers skills in the application root. Keep the adjacent docs with the skills so their relative links resolve.

## Enable discovery in an application

When the user wants project-local skill discovery and Terra is installed under `node_modules`, run this from the application root.

```sh
node node_modules/@realityfork/terra/dist/agent-kit/setup.mjs --install
node node_modules/@realityfork/terra/dist/agent-kit/setup.mjs --check
```

The command creates only [the Terra skill](consumer/terra/SKILL.md) at `.agents/skills/terra/SKILL.md` and any missing parent directories. The skill routes to the installed kit. Existing rules, dependencies and customized skills stay untouched. There is no install hook. For hosts without project skills, point the agent to this index. With another package layout, resolve the installed Terra directory and read its kit directly.

## Find a public API

Run from the application root, even before installing a project skill. In a built checkout substitute `packages/terra-experimental` for `node_modules/@realityfork/terra`.

```sh
node node_modules/@realityfork/terra/dist/agent-kit/setup.mjs --find createFrameCapture
node node_modules/@realityfork/terra/dist/agent-kit/setup.mjs --find pickRay
```

This read-only lookup returns JSON with the package version, import paths (`from`), value or type, declaration file and 1-based line, plus examples when available. Resolve file paths from the package root. Import only from a listed entry point. For example, `createFrameCapture` lives in `@realityfork/terra/performance`. `pickRay` is a method on `TerraStaticGlbRenderer`, so call it on the renderer.

Search ignores case and prefers an exact export, then an exact member, then fragments such as `orbitcam`. Up to three results include short declarations (`signature`) and concise source comments (`summary`) when available. `memberKind` distinguishes methods from properties declared directly on exported classes, interfaces and object type aliases. Use the class itself for `static` members and an instance otherwise. Try `gpuLod` to see both options or `TerraMixedSceneOptions.gpuLod` to isolate the mixed path. Narrow the query when `total` exceeds 12. For a factory's inferred return object, inspect its declaration. For concepts use the [task map](#task-map).

## Install the version you are documenting

For a source installation of **@realityfork/terra**, run these commands with Node.js 22 in the Terra checkout.

```sh
npm ci
npm run build
```

If the checkout is named `terra` and is a sibling of the app, run this command in the app. Adjust the path to the checkout if needed.

```sh
npm install ../terra/packages/terra-experimental
```

Terra declares `@webgpu/types` as a peer. For a TypeScript browser app include `DOM` and `ES2022` in `lib`; add `@webgpu/types` if the app restricts `compilerOptions.types`. Use a local dev server or HTTPS and a browser with WebGPU for rendering. Headless runtime and ECS tests run in Node.

If Terra is already installed, open `node_modules/@realityfork/terra/dist/agent-kit/docs/agent/index.md`. Package declarations and recipes belong to the same build. Copy TypeScript examples and their local dependencies into your application before importing them. A relative `.js` import in a NodeNext example points to the sibling `.ts` source. Use the installed declarations when a different checkout or an old answer disagrees.

## Public entry points

| Import | Use |
| --- | --- |
| `@realityfork/terra/browser-graphics` | Call `requestTerraBrowserGraphics(canvas)` to acquire a WebGPU device and context or a WebGL 2 context. Use the Terra mesh pass from `@realityfork/terra/webgl2` for WebGL 2. Upload geometry once, call `begin` per frame and submit visible material groups. Instance buffers are versioned and skeletons use floating-point bone palettes. Release the selected backend at teardown. |
| `@realityfork/terra/webgl2` | Separate WebGL 2 mesh rendering for an application with an explicit [backend choice](scenarios.md#choose-a-browser-backend). |
| `@realityfork/terra/performance` | [Capture frame intervals and CPU work](recipes/performance.md#capture-fps-and-cpu-work) with `createFrameCapture`. |
| `@realityfork/terra/render` | Renderer, cameras, primitives, GLB import, animation, lighting, GPU particles, picking, GPU skinning and geometry helpers. |
| `@realityfork/terra/runtime` | App scheduler, fixed time, scopes, commands, events and tasks. |
| `@realityfork/terra/ecs` | Terra ECS and its optional runtime binding. |
| `@realityfork/terra/vfx` | Optional recipe-based VFX playback. |
| `@realityfork/terra` | Public rendering API plus integrations such as input, character collision, presentation, terrain and world streaming. |

The package `exports` and matching declarations define the public surface. Some exposed renderer modes have narrow eligibility and explicit fallback. Use the [renderer mode matrix](../architecture/static-renderer-passes.md) when combining shadows, transparency, GPU LOD and GI. Treat private shader and demo adapters as implementation references until you can express the solution through an exported API.

## Project plans

- [A standalone 3D viewer](plans/viewer.md)
- [A small 3D game](plans/small-game.md)
- [A game or scene with animated crowds](plans/crowd-game.md)
- [A flyable streamed world](plans/streamed-world.md)

## Task map

| Area | Go straight to a recipe | Skill |
| --- | --- | --- |
| Migrate to Terra | [Three.js and React Three Fiber](recipes/migrate-three.md) · [PixiJS and @pixi/3d](recipes/migrate-pixi.md) · [Transform and projection helpers](code/migrate-transforms.ts) | [terra-migration](../../.agents/skills/terra-migration/SKILL.md) |
| [Rendering](recipes/rendering.md) | [Tap selection](recipes/views-and-interaction.md#select-an-object-on-tap) · [Split-screen picking](recipes/views-and-interaction.md#pick-through-the-correct-camera) · [Portrait / minimap](recipes/views-and-interaction.md#draw-a-portrait-or-minimap) · [Occluded flare](recipes/views-and-interaction.md#hide-a-flare-behind-a-pillar) · [Terrain pin](recipes/views-and-interaction.md#pin-a-marker-to-a-terrain-triangle) · [Music-driven camera](recipes/views-and-interaction.md#fly-a-camera-to-a-soundtrack) | [terra-rendering](../../.agents/skills/terra-rendering/SKILL.md) |
| [Materials and lighting](recipes/lighting.md) | [Edit material](recipes/light-and-surface.md#change-a-material-without-rebuilding-geometry) · [Wet stone](recipes/light-and-surface.md#make-wet-stone-look-like-stone) · [Shadow coverage](recipes/light-and-surface.md#fit-a-shadow-to-the-playable-area) · [Environment / GI](recipes/light-and-surface.md#separate-environment-fill-from-bounced-light) · [HDR exposure](recipes/light-and-surface.md#expose-a-bright-emitter-without-bleaching-the-room) · [Valley fog](recipes/light-and-surface.md#fill-a-valley-with-height-fog) · [Day / night](recipes/light-and-surface.md#change-the-time-of-day) · [Framed mirror](recipes/light-and-surface.md#reflect-a-small-exhibit-in-a-framed-mirror) | [terra-lighting](../../.agents/skills/terra-lighting/SKILL.md) |
| [Runtime and ECS](recipes/gameplay.md) | [Walk / jump](recipes/game-systems.md#walk-and-jump-on-a-mesh) · [Push a prop](recipes/game-systems.md#push-a-prop-with-physics) · [Hit / defeat](recipes/game-systems.md#turn-a-hit-into-one-defeat) · [Waves / neighbors](recipes/game-systems.md#spawn-a-wave-and-separate-its-neighbors) · [Dirty ECS extraction](recipes/game-systems.md#publish-only-changed-entities) · [Replace a request](recipes/game-systems.md#replace-a-pending-asset-request) | [terra-gameplay](../../.agents/skills/terra-gameplay/SKILL.md) |
| [Assets and animation](recipes/animation.md) | [External glTF](recipes/assets-and-motion.md#load-a-gltf-with-external-buffers-and-images) · [Nested GLB](recipes/assets-and-motion.md#move-a-nested-model) · [Instanced props](recipes/assets-and-motion.md#place-a-forest-or-street-of-repeated-props) · [Sockets](recipes/assets-and-motion.md#attach-a-prop-at-an-authored-socket) · [Foot contacts](recipes/assets-and-motion.md#blend-walk-and-run-at-matching-foot-contacts) · [Crowd poses](recipes/assets-and-motion.md#choose-an-animation-budget-for-a-crowd) | [terra-animation](../../.agents/skills/terra-animation/SKILL.md) |
| [VFX and particles](recipes/vfx.md) | [Rune aura](recipes/effect-patterns.md#reveal-a-rune-in-two-phases) · [Knockout fragments](recipes/effect-patterns.md#turn-a-knockout-into-fragments) · [Constant-spacing trails](recipes/effect-patterns.md#leave-a-trail-at-constant-spacing) · [GPU weather](recipes/effect-patterns.md#simulate-dense-weather-on-the-gpu) · [Effect budgets](recipes/effect-patterns.md#keep-critical-cues-visible-at-capacity) · [Floating hull / spray](recipes/effect-patterns.md#float-an-object-on-animated-water) | [terra-vfx](../../.agents/skills/terra-vfx/SKILL.md) |
| [Performance and worlds](recipes/performance.md) | [Stutter](recipes/performance.md#diagnose-stutter) · [Blurry street](recipes/world-and-frame-time.md#pinpoint-a-street-that-stays-blurry) · [Flight prefetch](recipes/world-and-frame-time.md#prefetch-a-camera-flight-without-starving-the-present) · [Collision boundaries](recipes/world-and-frame-time.md#walk-across-a-streaming-boundary) · [Region persistence](recipes/world-and-frame-time.md#restore-changes-after-a-region-unload) · [Terrain cache](recipes/world-and-frame-time.md#cache-terrain-as-the-camera-moves) · [Loading / frame time](recipes/world-and-frame-time.md#measure-loading-and-steady-frames-separately) | [terra-performance](../../.agents/skills/terra-performance/SKILL.md) |

For a checkout contributor, the `src/terra/README.md` source map explains ownership and layering. For API usage, see the installed package README and the [runtime contract](../terra-runtime.md). The archive includes the skills and working examples. Run the VFX authoring CLI and preview from the source checkout.
