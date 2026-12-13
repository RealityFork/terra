# Terra GLB compatibility audit

This opt-in check compares the Khronos glTF-Validator result with Terra's two narrow GLB import APIs:

- `parseStaticSceneGLB`
- `parseSkinnedSceneGLB`

It does not test rendering, browser behavior, WebGPU, visual fidelity, or complete glTF support. A Khronos-valid asset may be deliberately outside either Terra importer subset.

## External assets and licenses

Use local copies supplied by the user. Do not add sample binaries to this repository.

Small Khronos samples suitable for an initial check:

- [Box Vertex Colors](https://github.com/KhronosGroup/glTF-Sample-Assets/tree/main/Models/BoxVertexColors) is tagged `core, testing`, describes a simple unit cube with a vertex color attribute, and is listed as CC0-1.0 in the model README and repository REUSE metadata.
- [Simple Skin](https://github.com/KhronosGroup/glTF-Sample-Assets/tree/main/Models/SimpleSkin) is tagged `core, testing` and is a minimal skinning sample; its [model README](https://github.com/KhronosGroup/glTF-Sample-Assets/blob/main/Models/SimpleSkin/README.md) identifies CC0-1.0.
- [Simple Meshes](https://github.com/KhronosGroup/glTF-Sample-Assets/tree/main/Models/SimpleMeshes) is tagged `core, testing`; its [model README](https://github.com/KhronosGroup/glTF-Sample-Assets/blob/main/Models/SimpleMeshes/README.md) identifies CC0-1.0.

The Khronos repository says each model's own README contains detailed licensing. Keep its license/credit metadata with local test materials. The validator code is the official Khronos validator; its repository and npm Node package are Apache-2.0. This repository does not install it or add it to runtime dependencies.

## Prerequisites

- Node.js and the repository's existing `tsx` dev tool.
- A local `gltf-validator` npm package module, such as `<external-dir>/node_modules/gltf-validator/index.js`. It must expose `validateBytes` as documented by Khronos. The harness sets `format`, `externalResourceFunction`, `writeTimestamp: false`, and `maxIssues: 0` (unlimited issues) using the official Node API options.
- A local file or directory containing `.glb` and/or `.gltf` samples. `.gltf` external resources are read only from inside the asset's directory. URI schemes, absolute/UNC paths, traversal, and symlink targets outside that directory are rejected. The host may prevent the symlink security test from running; that check is explicitly reported as skipped in that case.

## Run

From the repository root, place your test files in the ignored `artifacts/samples/` directory and install the optional validator in an isolated tools directory. Keep the validator version fixed when comparing reports.

```sh
npm install --prefix artifacts/tools gltf-validator
npx tsx scripts/terra-gltf-compat.ts --assets artifacts/samples/BoxVertexColors.glb --validator-module ./artifacts/tools/node_modules/gltf-validator/index.js
```

To audit the whole folder and save a report, run

```sh
npx tsx scripts/terra-gltf-compat.ts --assets artifacts/samples --validator-module ./artifacts/tools/node_modules/gltf-validator/index.js --report artifacts/terra-gltf-compat.json
```

The script does not fetch assets, install packages, modify the assets, or write a report unless `--report` is explicitly supplied. glTF-Validator's `validateBytes` API receives local external-resource reads for `.gltf` files. No remote URI is fetched. Validator timestamps are disabled and all issues are retained to make reports stable and complete; the report records the asset basename and SHA-256 instead of an absolute machine path.

## Reading the report

Each entry reports validator execution and Terra outcomes separately:

- `validator.status = completed`: see Khronos `issues.numErrors`, warnings, and the complete validator report.
- `validator.status = validator-error`: the validator could not run or rejected the request; this is a tool/setup failure, not an asset conformance result.
- `supported`: that specific Terra importer accepted the asset.
- `expected-unsupported`: a Terra importer explicitly rejected a known feature outside its current subset (for example, a static importer receiving skinning, or the skin importer receiving an asset with no skin).
- `import-error`: Terra threw an error not recognized as a deliberate subset rejection; investigate as a possible importer defect or an invalid/unexpected input.
- `unsupported-format`: Terra's compared APIs receive GLB only; for a `.gltf` JSON file, validator validation still runs, but Terra is marked not applicable.

A Khronos validator error is a conformance result. A Terra expected-unsupported result is a feature-coverage result. Neither should be conflated with an unexpected Terra import error. Warnings are retained in the report and do not by themselves fail the command. The process exits nonzero for validator errors/tool failures or unexpected Terra import errors; known unsupported features do not fail it.

The script may misclassify an unrecognized deliberate rejection as `import-error`; review the attached message before treating it as a confirmed bug. It intentionally does not turn a pair of importer outcomes into a broad compatibility percentage.

## Harness tests

The local test uses a generated minimal GLB and an in-memory mock validator API; it does not claim Khronos validation or use external assets:

```powershell
npx tsx --test scripts/terra-gltf-compat.test.ts
npx tsc --noEmit
```

## Official references

- [Khronos glTF Sample Assets repository](https://github.com/KhronosGroup/glTF-Sample-Assets)
- [Box Vertex Colors model README](https://github.com/KhronosGroup/glTF-Sample-Assets/blob/main/Models/BoxVertexColors/README.md)
- [Simple Skin model README and license](https://github.com/KhronosGroup/glTF-Sample-Assets/blob/main/Models/SimpleSkin/README.md)
- [Simple Meshes model README and license](https://github.com/KhronosGroup/glTF-Sample-Assets/blob/main/Models/SimpleMeshes/README.md)
- [Khronos validator Node module options](https://github.com/KhronosGroup/glTF-Validator/blob/main/node/module.mjs)
- [Khronos Sample Assets license metadata](https://github.com/KhronosGroup/glTF-Sample-Assets/blob/main/REUSE.toml)
- [Khronos glTF-Validator README and CLI](https://github.com/KhronosGroup/glTF-Validator/blob/main/README.md)
- [Khronos glTF-Validator Node API](https://github.com/KhronosGroup/glTF-Validator/blob/main/node/README.md)
- [Khronos glTF-Validator license](https://github.com/KhronosGroup/glTF-Validator/blob/main/LICENSE)
