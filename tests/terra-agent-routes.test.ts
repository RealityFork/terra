import assert from 'node:assert/strict';
import { mkdir, mkdtemp, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import { buildAgentApiIndex, checkAgentRoutes, checkMarkdownLinks } from '../packages/terra-experimental/agent-kit.mjs';

function guides() {
  return new Map<string, string | null>([
    ['docs/agent/index.md', '# Tasks\r\n[View](plans/view.md#first-frame) [More](#tasks)'],
    ['docs/agent/plans/view.md', [
      '## First frame', '[Map](../index.md)', '[Draw](../code/draw.ts)', '[Skill](../../../.agents/skills/terra/SKILL.md)',
      '[Second](#first-frame-1)', '## First frame', '```ts', '// [Example](uninstalled.ts)', '```',
    ].join('\n')],
    ['docs/agent/code/draw.ts', null],
    ['.agents/skills/terra/SKILL.md', '[Further reading](https://example.com/)'],
  ]);
}

test('standalone guides retain heading checks without an agent map or full reachability', () => {
  const files = new Map<string, string | null>([
    ['README.md', '[Setup](docs/viewer.md#setup)'],
    ['docs/viewer.md', '# Setup\n[Private](missing.md)'],
    ['other.md', null],
  ]);
  const rootOnly = (name: string) => name === 'README.md';
  const edges = checkMarkdownLinks(files, rootOnly);
  assert.deepEqual([...edges.keys()], ['README.md']);
  assert.deepEqual(edges.get('README.md'), [
    { target: 'docs/viewer.md', fragment: 'setup', source: 'docs/viewer.md#setup' },
  ]);
  assert.throws(() => checkMarkdownLinks(files), /missing\.md/);
  files.set('docs/viewer.md', '# Installation');
  assert.throws(() => checkMarkdownLinks(files, rootOnly), /viewer\.md#setup/);
});

test('the agent map resolves nested skills, cycles and headings without following code comments', () => {
  assert.doesNotThrow(() => checkAgentRoutes(guides()));
});

test('agent links must match the installed path, case and heading even on Windows', () => {
  for (const link of ['plans/View.md', 'plans/view.md#missing', '#missing', '../../src/private.ts', '../%2E%2E/private.md']) {
    const files = guides();
    files.set('docs/agent/index.md', '[Open](' + link + ')');
    assert.throws(() => checkAgentRoutes(files), /Broken agent-kit link in docs\/agent\/index.md/);
  }
});

test('agent guides, examples and skills must be reachable from the shipped entry point', () => {
  for (const path of ['docs/agent/plan.md', 'docs/agent/code/lost.ts', '.agents/skills/lost/SKILL.md']) {
    const files = guides();
    files.set(path, path.endsWith('.md') ? '# Unlinked' : null);
    assert.throws(() => checkAgentRoutes(files), /Unreachable from the agent map/);
  }
  assert.throws(() => checkAgentRoutes(new Map()), /Missing agent map/);
});

test('API lookup follows aliases and type-only exports, linking calls by declaration identity', async t => {
  const root = await mkdtemp(join(tmpdir(), 'terra-agent-index-'));
  t.after(() => rm(root, { recursive: true, force: true }));
  const kit = join(root, 'agent-kit');
  await mkdir(kit);
  await writeFile(join(root, 'index.d.ts'), "export * from './render.js';\n");
  await writeFile(join(root, 'render.d.ts'), [
    "export { Internal as Orbit } from './camera.js';",
    "export type { Options, Input } from './camera.js';",
  ].join('\n'));
  await writeFile(join(root, 'camera.d.ts'), [
    'export declare class Options { readonly zoom: number; }',
    'export declare class Internal {',
    '  protected update(): void;',
    '  reset(): void;',
    '  /** Create a camera with the default lens. */',
    '  static create(): Internal;',
    '}',
    'export declare type Input = { /** Heading in radians. */ angle: number };',
    'export declare function unlisted(): void;',
  ].join('\r\n'));
  const viewer = join(kit, 'viewer.ts'), other = join(kit, 'other.ts');
  await writeFile(viewer, "import { Orbit as Camera } from 'sample/render'; new Camera().reset();");
  await writeFile(other, "const unrelated = { reset() {} }; unrelated.reset();");
  const index = buildAgentApiIndex({
    name: 'sample', version: '1.2.3',
    exports: { '.': { types: './dist/index.d.ts' }, './render': { types: './dist/render.d.ts' } },
  }, root, [viewer, other]);
  assert.equal(index.symbols.length, 7);
  const factory = index.symbols.find(item => item.member === 'create');
  assert.equal(factory.static, true);
  assert.equal(factory.summary, 'Create a camera with the default lens.');
  const angle = index.symbols.find(item => item.member === 'angle');
  assert.equal(angle.name, 'Input');
  assert.equal(angle.signature, 'angle: number');
  const zoom = index.symbols.find(item => item.member === 'zoom');
  assert.equal(zoom.name, 'Options');
  assert.equal(zoom.memberKind, 'property');
  assert.equal(index.symbols.find(item => item.name === 'Options')?.kind, 'type');
  const orbit = index.symbols.find(item => item.name === 'Orbit' && !item.member);
  assert.equal(orbit?.kind, 'value');
  assert.deepEqual(orbit.from, ['sample', 'sample/render']);
  assert.deepEqual(index.symbols.find(item => item.member === 'reset'), {
    name: 'Orbit', kind: 'value', member: 'reset', memberKind: 'method', from: orbit.from,
    file: 'dist/camera.d.ts', line: 4, signature: 'reset(): void;', examples: ['dist/agent-kit/viewer.ts'],
  });
});
