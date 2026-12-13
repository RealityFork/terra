import { copyFile, mkdir, readFile, readdir, writeFile } from 'node:fs/promises';
import { dirname, extname, join, relative, posix, sep } from 'node:path';
import ts from 'typescript';
import { resolveManifestKey } from './manifest-path.mjs';

async function walkFiles(directory) {
  const collected = [];
  for (const entry of await readdir(directory, { withFileTypes: true })) {
    const path = join(directory, entry.name);
    if (entry.isDirectory()) collected.push(...await walkFiles(path));
    else if (entry.isFile()) collected.push(path);
  }
  return collected.sort();
}

// Use POSIX paths even on Windows. Supply Markdown for sources and heading
// targets. Other files need only a path and a null value.
export function checkMarkdownLinks(files, isGuide = () => true) {
  const edges = new Map(), headings = new Map();
  for (const [name, text] of files) {
    if (!name.endsWith('.md') || text === null) continue;
    // The kit uses ATX headings, inline links and fenced code examples.
    const prose = text.replace(/^```[^\n]*\n[\s\S]*?^```[ \t]*\r?$/gm, '');
    const ids = new Set();
    for (const [, title] of prose.matchAll(/^#{1,6}[ \t]+(.+)$/gm)) {
      const base = title.trim().toLowerCase().replace(/[^\p{L}\p{N} _-]/gu, '').replaceAll(' ', '-');
      let id = base;
      for (let n = 1; ids.has(id); n++) id = base + '-' + n;
      ids.add(id);
    }
    headings.set(name, ids);
    if (!isGuide(name)) continue;
    const links = [];
    edges.set(name, links);
    for (const [full, link, fragment] of prose.matchAll(/\]\(([^)#\s]*)(?:#([^)\s]+))?\)/g)) {
      if (/^(?:https?:|mailto:)/i.test(link)) continue;
      const target = link ? posix.join(posix.dirname(name), decodeURIComponent(link)) : name;
      links.push({ target, fragment, source: full.slice(2, -1) });
    }
  }

  for (const [name, links] of edges) {
    for (const { target, fragment, source } of links) {
      if (!files.has(target) || (fragment && headings.has(target) && !headings.get(target).has(decodeURIComponent(fragment)))) {
        throw new Error('Broken agent-kit link in ' + name + ': ' + source);
      }
    }
  }

  return edges;
}

export function checkAgentRoutes(files) {
  const entry = 'docs/agent/index.md';
  if (!files.has(entry)) throw new Error('Missing agent map: ' + entry);
  const isGuide = name => name.startsWith('docs/agent/') || name.startsWith('.agents/skills/');
  const edges = checkMarkdownLinks(files, isGuide);

  // Every task, code sample and skill must be discoverable without a repo search.
  const reachable = new Set([entry]);
  for (const name of reachable) {
    for (const { target } of edges.get(name) ?? []) reachable.add(target);
  }
  for (const name of files.keys()) {
    if ((name.startsWith('docs/agent/') || name.endsWith('/SKILL.md')) && !reachable.has(name)) {
      throw new Error('Unreachable from the agent map: ' + name);
    }
  }
}

// Resolve the same declaration barrels as the installed app. TypeScript runs
// only at build time. The shipped lookup needs just Node and this JSON file.
export function buildAgentApiIndex(manifest, outputRoot, examples) {
  const paths = {}, prefix = './dist/';
  for (const [key, { types }] of Object.entries(manifest.exports)) {
    if (!types?.startsWith(prefix)) throw new Error('Missing Terra declaration for ' + key);
    paths[manifest.name + key.slice(1)] = [resolveManifestKey(outputRoot, types.slice(prefix.length))];
  }
  const program = ts.createProgram([...Object.values(paths).flat(), ...examples], {
    module: ts.ModuleKind.NodeNext, target: ts.ScriptTarget.ES2022, types: [], paths,
  });
  const checker = program.getTypeChecker();
  function declaration(symbol) {
    return symbol?.flags & ts.SymbolFlags.Alias ? checker.getAliasedSymbol(symbol) : symbol;
  }

  // Only include complete short declarations. A truncated TypeScript type is unsafe to copy.
  function describe(item, node) {
    if (item.member && (ts.getCombinedModifierFlags(node) & ts.ModifierFlags.Static)) item.static = true;
    if ((item.member || ts.isFunctionDeclaration(node)) && node.name?.text === (item.member ?? item.name)) {
      const signature = node.getText().replace(/^export (?:declare )?/, '');
      if (signature.length <= 280 && !/[\r\n]/.test(signature)) item.signature = signature;
    }
    const note = ts.getJSDocCommentsAndTags(node).find(ts.isJSDoc)?.comment;
    if (typeof note === 'string' && note.length <= 220) item.summary = note.trim();
  }

  const records = new Map();
  function add(node, name, kind, from, memberKind) {
    const group = records.get(node) ?? [];
    let item = group.find(entry => entry.name === name && entry.kind === kind);
    if (!item) {
      const file = node.getSourceFile();
      const line = file.getLineAndCharacterOfPosition(node.getStart()).line + 1;
      const path = relative(outputRoot, file.fileName).split(sep).join('/');
      item = { name, kind, from: [], file: 'dist/' + path, line };
      if (memberKind) Object.assign(item, { member: node.name.text, memberKind });
      describe(item, node);
      group.push(item);
      records.set(node, group);
    }
    item.from.push(from);
  }

  for (const [from, [file]] of Object.entries(paths)) {
    const source = program.getSourceFile(file);
    const module = source && checker.getSymbolAtLocation(source);
    if (!module) throw new Error('Cannot read public declarations for ' + from);
    for (const symbol of checker.getExportsOfModule(module)) {
      const target = declaration(symbol);
      const node = target.declarations?.[0];
      if (!node) throw new Error('Missing declaration for ' + from + ' ' + symbol.name);
      const kind = target.flags & ts.SymbolFlags.Value && !symbol.declarations?.some(ts.isTypeOnlyExportDeclaration)
        ? 'value' : 'type';
      add(node, symbol.name, kind, from);
      const owner = ts.isTypeAliasDeclaration(node) ? node.type : node;
      if (!ts.isInterfaceDeclaration(owner) && !ts.isClassDeclaration(owner) && !ts.isTypeLiteralNode(owner)) continue;
      for (const member of owner.members) {
        if (!member.name || !ts.isIdentifier(member.name)) continue;
        if (ts.getCombinedModifierFlags(member) & (ts.ModifierFlags.Private | ts.ModifierFlags.Protected)) continue;
        if (ts.isMethodSignature(member) || ts.isMethodDeclaration(member)) {
          add(member, symbol.name, kind, from, 'method');
        } else if (ts.isPropertySignature(member) || ts.isPropertyDeclaration(member) || ts.isGetAccessorDeclaration(member)) {
          add(member, symbol.name, kind, from, 'property');
        }
      }
    }
  }

  // Link by symbol identity. A local helper also called "render" or "dispose"
  // is not an example of every API with a method of that name.
  for (const path of examples) {
    const example = 'dist/' + relative(outputRoot, path).split(sep).join('/');
    function visit(node) {
      if (ts.isIdentifier(node)) {
        const parent = node.parent;
        const option = parent.name === node && ts.isObjectLiteralExpression(parent.parent)
          ? checker.getContextualType(parent.parent)?.getProperty(node.text) : undefined;
        const target = declaration(option ?? checker.getSymbolAtLocation(node));
        for (const item of records.get(target?.declarations?.[0]) ?? []) {
          const files = item.examples ??= [];
          if (!files.includes(example)) files.push(example);
        }
      }
      ts.forEachChild(node, visit);
    }
    visit(program.getSourceFile(path));
  }
  return { package: manifest.name, version: manifest.version, symbols: [...records.values()].flat() };
}

export async function stageAgentKit(projectRoot, outputRoot) {
  const kitRoot = join(outputRoot, 'agent-kit');
  const agentDocs = (await walkFiles(join(projectRoot, 'docs/agent')))
    .filter(path => ['.md', '.ts'].includes(extname(path)));
  const skillsRoot = join(projectRoot, '.agents/skills');
  const skills = await Promise.all(['project', 'rendering', 'lighting', 'gameplay', 'animation', 'performance', 'vfx', 'migration'].map(async (area) => {
    const directory = join(skillsRoot, 'terra-' + area);
    const path = join(directory, 'SKILL.md');
    const header = (await readFile(path, 'utf8')).match(/^---\r?\n([\s\S]*?)\r?\n---(?:\r?\n|$)/)?.[1];
    const name = header?.match(/^name:\s*(\S+)[ \t]*$/m)?.[1];
    if (name !== 'terra-' + area || !header?.match(/^description:[ \t]+\S/m)) {
      throw new Error('Invalid description or name in ' + path);
    }
    if (area !== 'vfx') return [path];
    return [path, ...await walkFiles(join(directory, 'references')), ...await walkFiles(join(directory, 'assets'))];
  }));
  const paths = [
    ...agentDocs,
    ...skills.flat(),
    join(projectRoot, 'docs/terra-runtime.md'),
    join(projectRoot, 'docs/architecture/static-renderer-passes.md'),
  ];

  const installed = await Promise.all(paths.map(async (source) => {
    const name = relative(projectRoot, source).split(sep).join('/');
    const target = join(kitRoot, name);
    await mkdir(dirname(target), { recursive: true });
    await copyFile(source, target);
    return [name, extname(target) === '.md' ? await readFile(target, 'utf8') : null];
  }));
  await copyFile(join(projectRoot, 'packages/terra-experimental/setup-agent.mjs'), join(kitRoot, 'setup.mjs'));
  checkAgentRoutes(new Map(installed));

  const manifest = JSON.parse(await readFile(join(projectRoot, 'packages/terra-experimental/package.json'), 'utf8'));
  const examples = installed.filter(([path]) => path.endsWith('.ts')).map(([path]) => join(kitRoot, path));
  const index = buildAgentApiIndex(manifest, outputRoot, examples);
  await writeFile(join(kitRoot, 'api.json'), JSON.stringify(index) + '\n');
}
