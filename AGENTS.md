# Working with Terra

Start with [scenarios](docs/agent/scenarios.md) for a user request or the [agent map](docs/agent/index.md) for an API. Use [terra-project](.agents/skills/terra-project/SKILL.md) when several subsystems are involved. For one feature, go straight to its [recipe and focused skill](docs/agent/index.md#task-map).

For a migration from Three.js, React Three Fiber, PixiJS or @pixi/3d, start with [terra-migration](.agents/skills/terra-migration/SKILL.md). Preserve the source project's frame owner and verify visual and input parity before removing dependencies.

## Before changing code

- Identify the installed Terra version, ownership of the canvas and update loop, and a visible or testable outcome. Preserve the application's public behavior and resource lifetime.
- For consumer examples use only package exports. Keep GitHub gallery examples independent of adjacent checkouts, private assets and external services.
- Test the requested behavior, one failure mode and teardown. Report the backend actually exercised. Separate measured results from estimates.

## Working in this checkout

Use Node.js 22. Run `npm ci` to install locked dependencies, `npm run build` to type-check and build Terra, and `npm test` for the CPU suite. Run `npm run test:archive-consumer --prefix packages/terra-experimental` to check an isolated consumer of the packed library. Run `npm run dev` to serve browser fixtures with WebGPU.

When changing a public API or a recipe, update the affected route and run the archive consumer. If files are added to or removed from the agent kit, rebuild so `packages/terra-experimental/package.json` records the refreshed package file list.

Use the [source map](src/terra/README.md) to locate engine internals and the [test map](tests/README.md) to choose a focused check. Application code should use public package imports listed in the agent map. Prefer fixing a recipe or using a supported composition before adding an engine API.

## Gallery and browser checks

- For the gallery, run `npm run demo:gallery` after installing dependencies. Add a scene module in [examples/gallery](examples/gallery) and register it in [catalog.ts](examples/gallery/catalog.ts). [Cards and filters](examples/gallery/cards.ts) use that list. Keep the module, route and preview names aligned, and make the first frame deterministic. List additional source files in the entry's `sources`. Add the goal, public API, recipe and an observable check to [brief.ts](examples/gallery/brief.ts) for **View code → Agent brief**. Keep the text independent of any loaded files. For expensive generation, see the [Caldera worker](examples/gallery/caldera.worker.ts) and its [cancellation path](examples/gallery/caldera.ts). The gallery imports the same [rigid group](docs/agent/code/rigid-group.ts) example that ships in the kit.
- After changing the scene, run `npm run build`, then `npm run previews:gallery` to capture real WebGPU frames. Inspect the images. Run `npm run build:gallery` to produce the static `dist/gallery/` site, then `npm run test:gallery` in headless Chrome with WebGPU. Check narrow screens, reduced motion, teardown and fallback with the source still accessible. Keep the scene list in [the check](scripts/check-gallery.mjs) current.
- For the original games and rendering labs, use the [collection](examples/gallery/labs/collection.ts) and [implementation guides](examples/gallery/labs/guide.ts). Keep engine-specific dependencies in [engine-lab.ts](examples/gallery/labs/engine-lab.ts). Run `npm run test:gallery:labs` after the gallery build in hardware Chrome. The optional `npm run demo:collection` command enables Helsinki streaming. Keep remote tiles out of the default gallery. Use lazy URL imports for large files under `examples/gallery/assets` and update its SHA-256 manifest when replacing them.
- The gallery's [local input checks](scripts/check-gallery-inputs.mjs) use a generated tone, a fixture GLB and a malformed model. For software CI use `npm run test:gallery -- --software`. Keep hardware and software timings separate.
- For engine changes, run `npm run test:renderer -- --list` and choose the matching pages, for example `npm run test:renderer -- lighting normals ibl`. Omit the names for the full selection. Use `--software` for SwiftShader. This headless check also verifies the adapter and uncaptured GPU errors. A skipped browser check fails the run.
- For manual diagnostics, `npm run dev` serves pages such as `/tests/terra-directional-shadow-browser.html`. Use `npm run build:checks` and `npm run build:baked-gi-checks` for the production bundles. Run `npm run test:release-browser` to check the installed package, interactive recipes and engine fixtures on hardware WebGPU. See [alpha status](docs/release-alpha.md) and [package constraints](packages/terra-experimental/README.md#current-limits).

## Application handoff

For a project outside this repository, follow [installed skill setup](docs/agent/index.md#enable-discovery-in-an-application) when requested. A regular install leaves project rules alone. Run `node packages/terra-experimental/dist/agent-kit/setup.mjs --find pickRay` after building to locate an export or member in the packaged API. Test setup changes in the temporary archive consumer. If the task is a bug report, start with [troubleshooting](docs/agent/troubleshooting.md).

## Gallery source map

| Task | Checkout example | Reusable technique |
| --- | --- | --- |
| Procedural geometry and repeated props | [Solar Knot](examples/gallery/solar.ts), [Phase Shift](examples/gallery/wave.ts), [Drift Field](examples/gallery/drift.ts), [Bloom](examples/gallery/bloom.ts) | [Rigid groups](docs/agent/code/rigid-group.ts) and [renderer setup](examples/gallery/stage.ts) |
| Direct lighting and day/night controls | [Beacon Bay](examples/gallery/island.ts) | [Emitter and point light](docs/agent/recipes/light-and-surface.md#expose-a-bright-emitter-without-bleaching-the-room) |
| Local audio and synchronized motion | [Pulse Rings](examples/gallery/pulse.ts) | [Local audio](docs/agent/code/local-audio.ts) and [player lifetime](examples/gallery/player.ts) |
| Inspect a local GLB | [Orrery](examples/gallery/studio.ts) | [Orbit and picking](docs/agent/code/inspect-model.ts) and [camera controls](examples/gallery/orbit.ts) |
| Simulate collisions and player input | [Cascade](examples/gallery/cascade.ts) | [Fixed timestep](docs/agent/code/fixed-step.ts) and [playable session](docs/agent/code/pickup-game.ts) |
| Compute many transforms on the GPU | [Spiral Atlas](examples/gallery/spiral.ts) | [Frame measurements](docs/agent/code/frame-monitor.ts) and [performance](docs/agent/recipes/performance.md) |
| Generate a landscape with glowing lava | [Caldera](examples/gallery/caldera.ts) | [Materials and lighting](docs/agent/recipes/light-and-surface.md) |

## Choose the smallest composition that meets the request

- Viewer or one small scene: use the render entry point directly.
- Game with input and predictable steps: add runtime. Use ordinary state for a few objects, or Terra ECS for systems that process many related entities.
- Physics and gameplay own simulation state. Render transforms are derived. Put application work in modules and release owned resources with their scope.
- Add world streaming when spatial content needs independent loading and eviction.
- When enabling a rendering path, check the renderer's returned mode and fallback reason. Measure CPU and GPU separately before choosing an optimization.
