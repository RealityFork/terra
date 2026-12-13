import { execFileSync } from 'node:child_process';
import { lstatSync, readFileSync, readdirSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { forbiddenFile, inspectContent } from './release-content.mjs';

const root = fileURLToPath(new URL('../', import.meta.url));
const options = new Set(process.argv.slice(2));
for (const option of options) {
  if (!['--artifacts', '--history'].includes(option)) throw new Error('Unknown option: ' + option);
}
function git(...args) {
  return execFileSync('git', args, { cwd: root, encoding: 'utf8', maxBuffer: 64 * 1024 * 1024 });
}
let count = 0, failures = 0;
function report(label, kind, line) {
  failures++;
  if (failures <= 25) console.error(label + (line ? ':' + line : '') + ' — ' + kind);
}
function inspect(label, content) {
  count++;
  // Include embedded strings in GLB, images and other binary resources.
  for (const { kind, line } of inspectContent(content)) report(label, kind, line);
}
function inspectPath(file, label) {
  if (forbiddenFile(label)) report(label, 'sensitive filename');
  const stat = lstatSync(file);
  if (!stat.isFile()) return report(label, 'expected regular file');
  inspect(label, readFileSync(file, 'latin1'));
}
const paths = git('ls-files', '-z', '--cached', '--others', '--exclude-standard').split('\0').filter(Boolean);
for (const name of paths) inspectPath(join(root, name), name);

function tree(folder, prefix) {
  const children = readdirSync(folder, { withFileTypes: true });
  if (!children.length) report(prefix, 'empty output directory');
  for (const item of children) {
    const file = join(folder, item.name);
    const label = prefix + '/' + item.name;
    if (item.isDirectory()) tree(file, label);
    else inspectPath(file, label);
  }
}
if (options.has('--artifacts')) {
  const site = resolve(root, process.env.TERRA_SITE_OUT_DIR || 'dist/site');
  tree(site, 'site');
  tree(join(root, 'packages/terra-experimental/dist'), 'package');
}
if (options.has('--history')) {
  if (git('rev-parse', '--is-shallow-repository').trim() !== 'false') {
    throw new Error('History checks require a complete clone.');
  }
  inspect('commit metadata', git('log', '--all', '--format=%an %ae %cn %ce %B'));
  inspect('references', git('for-each-ref', '--format=%(refname) %(taggeremail) %(contents)'));
  // Inspect each blob once even when many commits share the same tree.
  const entries = git('rev-list', '--objects', '--all').trim().split('\n');
  const objects = new Map(entries.map(line => {
    const [oid, ...path] = line.split(' ');
    return [oid, path.join(' ')];
  }));
  for (const [oid, name] of objects) {
    if (forbiddenFile(name)) report(oid.slice(0, 10), 'sensitive filename in history');
  }
  // Bound memory by a small batch or the largest individual blob. The whole
  // history can be much larger than one checkout of the gallery.
  const input = [...objects.keys()].join('\n') + '\n';
  const sizes = execFileSync('git', ['cat-file', '--batch-check'], {
    cwd: root, input, encoding: 'utf8', maxBuffer: 64 * 1024 * 1024,
  });
  const pending = [];
  let bytes = 0;
  function flush() {
    if (!pending.length) return;
    const batch = execFileSync('git', ['cat-file', '--batch'], {
      cwd: root, input: pending.join('\n') + '\n', maxBuffer: bytes + 128 * pending.length,
    });
    let cursor = 0;
    for (const expected of pending) {
      const end = batch.indexOf(10, cursor);
      const [oid, type, size] = batch.toString('ascii', cursor, end).split(' ');
      const next = end + 1 + Number(size);
      if (end < 0 || oid !== expected || type !== 'blob' || batch[next] !== 10) {
        throw new Error('Incomplete Git object');
      }
      inspect('blob ' + oid.slice(0, 10), batch.toString('latin1', end + 1, next));
      cursor = next + 1;
    }
    pending.length = 0;
    bytes = 0;
  }
  for (const record of sizes.trim().split('\n')) {
    const [oid, type, size] = record.split(' ');
    if (!Number.isSafeInteger(Number(size))) throw new Error('Missing Git object');
    if (type !== 'blob') continue;
    if (bytes + Number(size) > 24 * 1024 * 1024) flush();
    pending.push(oid);
    bytes += Number(size);
  }
  flush();
}
console.log('Release scan:', count, 'inputs,', failures, 'findings');
if (failures) process.exitCode = 1;
