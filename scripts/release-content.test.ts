import assert from 'node:assert/strict';
import test from 'node:test';
import { forbiddenFile, inspectContent } from './release-content.mjs';

test('release scan detects workstation data in logs and serialized payloads without disclosing values', () => {
  const win = ['C:', 'Users', 'fixture', 'src'].join('\\');
  for (const sample of [win, JSON.stringify(win), ['file:///', 'Z:', '/private'].join(''),
    '/' + 'home/fixture/src', 'X:' + '%5cwork%5cfixture', 'ghp_' + 't'.repeat(36),
    '-----BEGIN ' + 'PRIVATE KEY-----', 'https://' + 'fixture:example@localhost',
    '//registry.npmjs.org/:' + '_authToken=' + 'example-token']) {
    const issues = inspectContent('first\n' + sample);
    assert.ok(issues.length > 0);
    assert.equal(issues[0].line, 2);
    assert.ok(!JSON.stringify(issues).includes(sample));
  }
});

test('release scan allows public examples and distinguishes secrets from templates', () => {
  for (const name of ['.env', 'app/.env.local', 'keys/id_ed25519', 'config/server.key']) assert.ok(forbiddenFile(name));
  for (const name of ['.env.example', 'docs/README.md', 'app/key.ts']) assert.ok(!forbiddenFile(name));
  for (const source of ['http://127.0.0.1:5173', 'file:///outside.bin', '../terra/packages', '//registry.npmjs.org/:' + '_authToken=' + '$' + '{NPM_TOKEN}']) {
    assert.deepEqual(inspectContent(source), []);
  }
});
