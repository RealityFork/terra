# Choosing checks in a Terra checkout

Use this map when an agent changes engine or example code. Work from the repository root with Node.js 22. Start with a failing case. After the fix, repeat it and test disposal or invalid input.

## Pick the shortest useful test

| Change | First check | Follow up |
| --- | --- | --- |
| Agent guidance, API metadata or repository links | `npm run test:files -- tests/terra-agent-routes.test.ts "tests/repository/*.test.ts"` | `npm run test:archive-consumer --prefix packages/terra-experimental` installs the package into a temporary application. |
| Node transform uploads, sparse edits | `npm run test:files -- tests/terra-static-glb-renderer-acceptance.test.ts` | `npm run test:renderer -- node-poses` compares the GPU output with CPU world matrices. |
| Vertex layout, mesh import, LOD | `npm run test:files -- tests/terra-viewer-geometry.test.ts tests/terra-viewer-attribute-aware-lod-repack.test.ts` | `npm run test:renderer -- lod scene-lod glb-lod picking` |
| Shaders, materials, lights | `npm run test:files -- tests/terra-pbr-lighting.test.ts tests/terra-gltf-clearcoat.test.ts tests/terra-gltf-sheen.test.ts` | `npm run test:renderer -- lighting normals ibl shadows bloom hdr` |
| Setup, borrowed resources or device loss | `npm run test:files -- tests/terra-static-renderer-options.test.ts tests/terra-static-glb-renderer-lifecycle-review.test.ts` | `npm run test:release-browser` exercises the installed app and source fixtures. |
| Gallery navigation, controls or rendering | `npm run build` then `npm run build:gallery` | `npm run test:gallery` serves the production site under a subpath. See [gallery instructions](../AGENTS.md#gallery-and-browser-checks) for regenerating previews. |

Use `npm test` for the whole Node suite. It discovers nested `*.test.ts` files in this directory and in [scripts](../scripts), plus `*.test.mjs` under package consumer checks. Keep GPU-only cases in the browser run when Node has no WebGPU adapter. A missing adapter, uncaptured device error or skipped page fails that run.

## Check what a new checkout can build

Before sharing a Git branch, run `npm run test:checkout` to build Terra and the gallery with fresh dependencies in a temporary directory. The [source check](../scripts/check-checkout.mjs) copies files listed by Git, including untracked files that are eligible for commit. It uses the npm lockfile and verifies the generated package file list. Review `git status --short --untracked-files=all` for files you still need to add. The check leaves the index alone.

## Add a regression

- Place pure test code with its subsystem. [Repository checks](repository) cover package boundaries and the files visible in a checkout. Reuse prepared inputs in [support](support/terra). Keep local GLBs and textures under [fixtures](fixtures/public).
- For a WebGPU case, reduce the failure to one HTML entry and a TypeScript module. [Lighting](browser/terra-pbr-test.html) shares its CPU reference, WGSL inputs and numeric checks with the Node suite. Include a positive control for a valid GPU write when the expected result can be black.
- Register a routinely executed page once in the [renderer fixture list](../config/renderer-fixtures.mjs). Its result element defaults to `#result`. Set `data-state` to `pass` or `fail` and include the reason as text. Use `trigger` if a click starts the test. Include the TypeScript entry in [tsconfig](../tsconfig.json). The [browser build](../config/pages.ts) also includes manual diagnostic pages.
- `npm run test:renderer -- --list` shows the executable subset. Add `--software` to run a selection with SwiftShader. Use the same backend and viewport for before/after speed comparisons. State whether timing covers preparation, CPU encoding, GPU work or the complete frame.
