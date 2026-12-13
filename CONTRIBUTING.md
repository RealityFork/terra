# Contributing to Terra

A small, reproducible scene is the fastest way to explain a rendering issue. For a problem with an agent, include the shortest prompt that reproduces it and the API or recipe that led to the wrong result. For a potential vulnerability, use the [security policy](SECURITY.md).

## Start a change

Use Node.js 22. Run these commands from the repository root.

```sh
npm ci
npm run build
npm test
```

Keep each change focused on one observable outcome. Run `npm run demo:gallery` for an interactive example or `npm run demo:site` for the homepage and API index. Use the [source map](src/terra/README.md) to find the owner of the behavior.

## Check the affected path

| Change | Evidence to include |
| --- | --- |
| Rendering or shaders | Reproduce the original frame and validate the fix in a headless browser. Use `npm run test:renderer -- --list` to select fixtures. Include adapter, browser, resolution, backend and fallback reason. |
| Public API or agent instructions | Update examples and recipes alongside code. Run `npm run test:archive-consumer --prefix packages/terra-experimental` to verify a separate installed application. |
| Gallery | Run `npm run build:gallery` and `npm run test:gallery`. For lab changes also run `npm run test:gallery:labs`. Include the scene name and test re-entry. |
| Site | Run `npm run build:site` and `npm run test:site`. Check keyboard navigation, narrow layouts and direct URLs. |
| Performance | Provide the [workload and measurement protocol](docs/agent/recipes/performance.md). Compare equivalent inputs and include frame-time distributions. |

Add a regression test when practical. Exercise success, failure and cleanup. Explain any untested platform or skipped check. The [alpha checklist](docs/release-alpha.md) covers the full release.

## Open a pull request

- Describe the user-visible change, how to reproduce it and which checks passed.
- Use public package exports for application examples. Keep dependencies on other checkouts and private services out of the default gallery.
- For new media include its source, author, permitted uses, attribution and modifications. Update the relevant credits and SHA-256 manifest.
- Run `npm run check:release` and `git diff --check`. Review new files before committing. Remove credentials, absolute workstation paths and personal information from logs and recordings.

Use [AGENTS.md](AGENTS.md) when working with a coding agent.
