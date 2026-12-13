[![Terra, a WebGPU 3D engine for AI agents](docs/terra-cover.jpg)](#run-the-website)

**[Website](#run-the-website)　·　[39 demos](#explore-39-scenes)　·　[API index](docs/agent/index.md#find-a-public-api)　·　[Agent instructions](AGENTS.md)**

**Terra is a TypeScript 3D engine built for AI coding agents.** Describe what you want to see. Your agent can look up the API for this exact build, adapt a working scene and check the result against a concrete test.

## Run the website

Use Node.js 22. From the repository root, run

```sh
npm ci
npm run demo:site
```

Open the address printed by Vite. Drag **Solar Knot** to rotate it, switch to **Spiral Atlas** or **Caldera**, or open the gallery. The site includes a searchable TypeScript API index. Live scenes need WebGPU. Previews, source and agent briefs work without it.

## Give your agent a first task

Open this repository in your coding tool and paste this prompt.

```text
Read AGENTS.md. Run the Terra gallery and open Solar Knot.
Add a silver finish and let me switch back to the original colors.
Pause the knot, switch finishes and check that the camera stays still.
Show me the result and tell me what you tested.
```

The instructions are **already in the repository**. [Eight skills](.agents/skills) cover setup, rendering, animation, lighting, VFX, gameplay, performance and migration. [Scenarios](docs/agent/scenarios.md) connect a request to the relevant code and a way to verify it.

## Explore 39 scenes

Choose a scene and select **View code → Agent brief → Copy**. Paste the brief into your agent and add what you want to change. For just the [gallery](examples/gallery), use `npm run demo:gallery` after installing dependencies.

[![Spiral Atlas](examples/gallery/previews/spiral.jpg)](examples/gallery/spiral.ts) | [![Caldera](examples/gallery/previews/caldera.jpg)](examples/gallery/caldera.ts) | [![Cascade](examples/gallery/previews/cascade.jpg)](examples/gallery/cascade.ts)
:---:|:---:|:---:
**Spiral Atlas** · 32,768 stars on the GPU | **Caldera** · HDR lighting and terrain | **Cascade** · Fixed-step physics

Terra handles repeated geometry with instancing and GPU level of detail. [Million Relics](examples/gallery/labs/million/flight.ts) puts both to work. Use the renderer on its own, or add the [game runtime and ECS](examples/gallery/labs/gatebreaker/simulation.ts) for interactive worlds.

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

[Alpha status](docs/release-alpha.md) · [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md) · [Engine license · MIT](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md) · [Demo credits](examples/gallery/credits.html)
