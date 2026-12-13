import assert from 'node:assert/strict';
import { readdirSync, readFileSync } from 'node:fs';
import { join, relative, sep } from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';
import { checkMarkdownLinks } from '../../packages/terra-experimental/agent-kit.mjs';

const root = fileURLToPath(new URL('../../', import.meta.url));

test('checkout instructions and gallery links resolve with the exact spelling used on GitHub', () => {
  const entrypoints = [
    'README.md', 'AGENTS.md', 'CLAUDE.md', '.github/copilot-instructions.md',
    'CONTRIBUTING.md', 'SECURITY.md', '.github/PULL_REQUEST_TEMPLATE.md',
    'docs/release-alpha.md', 'src/terra/README.md', 'packages/terra-experimental/README.md', 'tests/README.md',
  ];
  const files = new Map<string, string | null>();
  function visit(folder: string) {
    for (const item of readdirSync(folder, { withFileTypes: true })) {
      if (['dist', 'node_modules', '.git', 'artifacts', '.vite'].includes(item.name)) continue;
      const path = join(folder, item.name);
      const key = relative(root, path).split(sep).join('/');
      if (item.isDirectory()) {
        files.set(key, null);
        files.set(key + '/', null);
        visit(path);
      } else if (item.isFile()) {
        files.set(key, key.endsWith('.md') ? readFileSync(path, 'utf8') : null);
      }
    }
  }
  visit(root);
  for (const key of entrypoints) assert.ok(files.get(key), 'Missing checkout entry ' + key);
  // Include architecture notes and asset credits as well as the main entry points.
  const links = checkMarkdownLinks(files);
  assert.match(files.get('CLAUDE.md')!, /^@AGENTS\.md\s*$/m);
  for (const key of ['README.md', '.github/copilot-instructions.md']) {
    assert.ok(links.get(key).some(({ target }) => target === 'AGENTS.md'), key + ' needs a route to AGENTS.md');
  }
});
