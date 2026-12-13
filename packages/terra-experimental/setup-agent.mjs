import { constants } from 'node:fs';
import { copyFile, lstat, mkdir, readFile, realpath } from 'node:fs/promises';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';

const kit = fileURLToPath(new URL('.', import.meta.url));
const template = join(kit, 'docs/agent/consumer/terra/SKILL.md');
const destination = '.agents/skills/terra/SKILL.md';

async function setup(command) {
  const localKit = join(process.cwd(), 'node_modules/@realityfork/terra/dist/agent-kit');
  if (await realpath(localKit) !== await realpath(kit)) {
    throw new Error('Run the setup script from the Terra installation in this application.');
  }
  await Promise.all(['scenarios.md', 'index.md'].map(name => readFile(join(kit, 'docs/agent', name))));
  const source = await readFile(template, 'utf8');
  let dir = process.cwd();
  for (const part of ['.agents', 'skills', 'terra']) {
    dir = join(dir, part);
    if (command === '--install') {
      try { await mkdir(dir); }
      catch (error) { if (error.code !== 'EEXIST') throw error; }
    }
    const entry = await lstat(dir);
    if (!entry.isDirectory() || entry.isSymbolicLink()) throw new Error('Expected an ordinary directory at ' + dir);
  }
  if (command === '--install') {
    try {
      await copyFile(template, destination, constants.COPYFILE_EXCL);
      console.log('Created ' + destination);
      return;
    } catch (error) {
      if (error.code !== 'EEXIST') throw error;
    }
  }
  const target = await lstat(destination);
  if (!target.isFile() || (await readFile(destination, 'utf8')).replaceAll('\r\n', '\n') !== source.replaceAll('\r\n', '\n')) {
    throw new Error('Existing ' + destination + ' differs. Left it unchanged. Compare against the installed consumer skill.');
  }
  console.log('Verified ' + destination);
}

async function findApi(term) {
  const { symbols, ...identity } = JSON.parse(await readFile(join(kit, 'api.json'), 'utf8'));
  const query = term.toLowerCase();
  const key = item => (item.member ?? item.name).toLowerCase();
  const exact = symbols.filter(item => key(item) === query ||
    (item.member && (item.name + '.' + item.member).toLowerCase() === query));
  const exports = exact.filter(item => !item.member);
  const matches = exports.length ? exports : exact.length ? exact : symbols.filter(item => key(item).includes(query));
  matches.sort((a, b) => key(a).length - key(b).length);
  // Broad searches should fit in a small agent context. Narrow to Owner.member for the declaration.
  const results = matches.slice(0, 12);
  const compact = matches.length > 3 ? results.map(({ signature, summary, ...item }) => item) : results;
  console.log(JSON.stringify({ ...identity, total: matches.length, matches: compact }, null, 2));
}

const args = process.argv.slice(2);
if (args.length === 2 && args[0] === '--find' && /^[\w$.]+$/.test(args[1])) {
  try {
    await findApi(args[1]);
  } catch (error) {
    console.error(error.code === 'ENOENT' ? 'Missing api.json in the installed Terra kit.' : error.message);
    process.exitCode = 1;
  }
} else if (args.length === 1 && ['--check', '--install'].includes(args[0])) {
  try {
    await setup(args[0]);
  } catch (error) {
    console.error(error.code === 'ENOENT'
      ? 'Missing Terra kit or project skill. From the application root run the installed setup.mjs with --install.'
      : error.message);
    process.exitCode = 1;
  }
} else {
  console.log('Use --find NAME for public API locations and examples (JSON, read-only).');
  console.log('Use --install to add ' + destination + ' or --check to verify it. Existing files are preserved.');
  if (args.length && (args.length !== 1 || args[0] !== '--help')) process.exitCode = 1;
}
