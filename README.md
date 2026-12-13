[![Terra, a WebGPU 3D engine for AI agents](docs/terra-cover.jpg)](https://realityfork.github.io/terra/)

**[Website](https://realityfork.github.io/terra/)　·　[Live gallery · 40 demos](https://realityfork.github.io/terra/gallery/)　·　[API index](https://realityfork.github.io/terra/api.html)　·　[Agent instructions](AGENTS.md)**

**Terra is a TypeScript 3D engine built for AI coding agents.** Describe what you want to see. Your agent can look up the API for this exact build, adapt a working scene and check the result against a concrete test.

## Explore 40 scenes

**[Open the live gallery on GitHub Pages →](https://realityfork.github.io/terra/gallery/)**

Pick a scene to run it in your browser. Live rendering uses WebGPU. Previews, source code and agent briefs are available on any device.

[![Spiral Atlas](examples/gallery/previews/spiral.jpg)](https://realityfork.github.io/terra/gallery/#spiral) | [![Caldera](examples/gallery/previews/caldera.jpg)](https://realityfork.github.io/terra/gallery/#caldera) | [![Cascade](examples/gallery/previews/cascade.jpg)](https://realityfork.github.io/terra/gallery/#cascade)
:---:|:---:|:---:
**Spiral Atlas** · 32,768 stars on the GPU | **Caldera** · HDR lighting and terrain | **Cascade** · Fixed-step physics

Fly through [Million Relics](https://realityfork.github.io/terra/gallery/#million) to see GPU level of detail in action, or play [Gatebreaker](https://realityfork.github.io/terra/gallery/#gatebreaker) to explore the game runtime and ECS.

To adapt a scene, select **View code → Agent brief → Copy** and paste the brief into your coding agent with the change you want.

## Give your agent a first task

Open this repository in your coding tool and paste this prompt.

```text
Read AGENTS.md. Run the Terra gallery and open Solar Knot.
Add a silver finish and let me switch back to the original colors.
Pause the knot, switch finishes and check that the camera stays still.
Show me the result and tell me what you tested.
```

The instructions are **already in the repository**. [Eight skills](.agents/skills) cover setup, rendering, animation, lighting, VFX, gameplay, performance and migration. [Scenarios](docs/agent/scenarios.md) connect a request to the relevant code and a way to verify it.

## Run the website

To run the [website](https://realityfork.github.io/terra/) locally, use Node.js 22 and run these commands from the repository root.

```sh
npm ci
npm run demo:site
```

Open the address printed by Vite. To run just the [gallery](https://realityfork.github.io/terra/gallery/), use `npm run demo:gallery` after installing dependencies.

## Moving an existing project?

Ask your agent to use [terra-migration](.agents/skills/terra-migration/SKILL.md). It has separate guides for [Three.js and React Three Fiber](docs/agent/recipes/migrate-three.md) and [PixiJS and @pixi/3d](docs/agent/recipes/migrate-pixi.md). Start with one scene and compare camera framing, animation and clicks before switching renderers.

## Use Terra in your own app

Build from source with `npm ci` and `npm run build` in the Terra repository. For this example, put the `terra` checkout and your app in the same parent directory. In your app, run the following commands. Adjust the relative path if you chose a different directory name.

```sh
npm install ../terra/packages/terra-experimental
node node_modules/@realityfork/terra/dist/agent-kit/setup.mjs --install
node node_modules/@realityfork/terra/dist/agent-kit/setup.mjs --check
```

The optional setup step adds one project skill and preserves existing instructions. If your tool doesn't discover skills, point it to `node_modules/@realityfork/terra/dist/agent-kit/docs/agent/index.md`.

<details>
<summary><strong>Search the API from a terminal or run City Streaming</strong></summary>

Use `npm run demo:collection` to include City Streaming, which fetches Helsinki tiles online.

After building Terra, your agent can also search the index from the terminal.

```sh
node packages/terra-experimental/dist/agent-kit/setup.mjs --find pickRay
```

The result includes the public import, declaration location and, where available, a signature, description and examples.

</details>

[Alpha status](docs/release-alpha.md) · [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md) · [Engine license · MIT](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md) · [Demo credits](https://realityfork.github.io/terra/gallery/credits.html)
