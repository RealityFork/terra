# Terra 0.1.0-alpha.2

This source release targets desktop WebGPU. The API can change during the alpha. Start with the [gallery](../README.md#explore-41-scenes) or build an ESM application with [the renderer](../packages/terra-experimental/README.md#current-limits). The runtime and ECS are optional.

## What to try

- Start [Solar Knot](../examples/gallery/solar.ts) and give your coding agent the [first task](../README.md#give-your-agent-a-first-task). The repository includes eight skills and versioned API lookup.
- Inspect [Million Relics](../examples/gallery/labs/million/flight.ts) for repeated geometry, GPU level selection and frame lighting. A scene's source population can be larger than its visible set. Use the [profiling guide](architecture/scene-performance-plan.md) to interpret counters.
- Port one interactive scene with the [Three.js](agent/recipes/migrate-three.md) or [PixiJS](agent/recipes/migrate-pixi.md) recipe. Compare framing, input and motion before removing any dependencies.

## Alpha limits

| Area | Scope |
| --- | --- |
| Browser | Use a secure context or loopback server and a WebGPU-capable browser. Source, previews and instructions remain accessible without WebGPU. |
| Backends | The gallery targets WebGPU. The separate WebGL 2 mesh API has a narrower feature set. See the [package entry points](../packages/terra-experimental/README.md#entry-points). |
| Geometry and lighting | Automatic detail preparation has mesh and material limits. Check the selected path and fallback reason. The frame API supports up to 16 point lights. Patch GI and imported glTF lights have separate limits. |
| Platforms | CI exercises Node.js 22 on Windows and Linux and software WebGPU on Linux. Hardware results apply to the adapter and browser tested. Mobile layout coverage alone does not establish GPU compatibility. |
| Data | The default gallery uses bundled assets. The optional `npm run demo:collection` includes City Streaming and downloads Helsinki tiles. See [credits](../examples/gallery/credits.html) for third-party sources. |

## Verify a source checkout

Use Node.js 22 at the repository root. Start in a fresh clone of the commit being evaluated.

```sh
npm ci
npm run check:release
npm run build
npm test
npm run build:checks
npm run build:baked-gi-checks
npm run build:gallery
npm run build:site
npm run check:release:artifacts
```

`npm run check:release:history` scans all reachable file versions, commit metadata and refs in a full clone. Run it on the exact history intended for publication. The release scanner looks for common workstation paths and credential patterns. Review any findings privately and supplement this with a dedicated secret scanner and asset review.

`npm run test:checkout` is an additional isolated install and build rehearsal. By default it includes pending untracked files outside Git ignore rules. For a release, run it from a clean clone and confirm `git status --short` remains empty.

## Verify the browser and installed package

Use Chrome or set `TERRA_BROWSER_CHANNEL` to an installed Playwright channel such as `msedge` or `chromium`. The browser checks run headlessly.

```sh
npm run test:site
npm run test:gallery
npm run test:gallery:labs
npm run test:release-browser
```

- The site check serves the built project under a repository prefix. It verifies prompts, API lookup, gallery navigation and a narrow viewport.
- Gallery checks cover the ten core examples and 31 additional labs. Exercise local GLB and audio input, invalid input recovery, scene switches, motion, LOD and adapter selection.
- The release browser check installs a packaged build in a temporary application and verifies imports, declarations, the agent kit, first frames, resize, device recovery and [renderer fixtures](../config/renderer-fixtures.mjs). Run `npm run test:release-soak` for repeated scene replacement.
- For a focused renderer change, use `npm run test:renderer -- --list` and then select the affected pages. On software WebGPU, use `npm run test:release-browser:software` and `npm run test:gallery -- --software`. Report hardware and software results separately.

## Preview the website

`npm run demo:site` serves the homepage, API index and gallery. The production build writes to `dist/site` by default. When overriding `TERRA_SITE_OUT_DIR`, choose an empty directory. Run `npm run test:site` for the fallback without WebGPU, `node scripts/check-site.mjs --live` for a hardware adapter or `node scripts/check-site.mjs --software` for SwiftShader.

The [Pages workflow](../.github/workflows/pages.yml) tests the site under a repository prefix. Manual runs build a preview by default. To deploy manually, choose the default branch and enable **publish**. Once the repository is public, publishing a GitHub release or prerelease deploys the site from that tag. Drafts and private releases do not trigger automatic deployment.

Before the first public release, verify asset permissions, review the history and configure GitHub Pages to use GitHub Actions. Check the homepage, `gallery/`, `gallery/#spiral` and `api.html` without signing in. Use the verified homepage URL for the repository website and README links.
