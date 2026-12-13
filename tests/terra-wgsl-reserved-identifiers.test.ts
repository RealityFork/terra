import test from 'node:test';
import assert from 'node:assert/strict';
import { readdirSync, readFileSync } from 'node:fs';
import { join, relative } from 'node:path';
import ts from 'typescript';

// This is a focused regression guard, not a WGSL compiler. The TypeScript AST
// keeps identifiers in surrounding application code out of the scan.
const reserved = new Set(['meta', 'target', 'patch']);
const wgslMarker = /@(?:vertex|fragment|compute|group|binding|workgroup_size)\b|\bvar\s*<\s*(?:uniform|storage|workgroup|private)\b|\bfn\s+\w+\s*\([^)]*\)\s*(?:->|\{)/;

function withoutWgslComments(source: string): string {
  let result = '', depth = 0, line = false;
  for (let i = 0; i < source.length; i++) {
    const pair = source.slice(i, i + 2);
    if (line) {
      if (source[i] === '\n') { line = false; result += '\n'; } else result += ' ';
    } else if (depth) {
      if (pair === '/*') { depth++; result += '  '; i++; }
      else if (pair === '*/') { depth--; result += '  '; i++; }
      else result += source[i] === '\n' ? '\n' : ' ';
    } else if (pair === '//') { line = true; result += '  '; i++; }
    else if (pair === '/*') { depth = 1; result += '  '; i++; }
    else result += source[i];
  }
  return result;
}

function shaderLiterals(source: string, file: string): string[] {
  const tree = ts.createSourceFile(file, source, ts.ScriptTarget.Latest, true, ts.ScriptKind.TS);
  const result: string[] = [];
  function visit(node: ts.Node): void {
    let literal: string | undefined;
    if (ts.isNoSubstitutionTemplateLiteral(node)) literal = node.text;
    else if (ts.isTemplateExpression(node)) {
      // The interpolated TypeScript expression is deliberately not WGSL text.
      literal = node.head.text + node.templateSpans.map(span => ' ' + span.literal.text).join('');
    }
    if (literal !== undefined) {
      const uncommented = withoutWgslComments(literal);
      if (wgslMarker.test(uncommented)) result.push(uncommented);
    }
    ts.forEachChild(node, visit);
  }
  visit(tree);
  return result;
}

function findReserved(source: string): string[] {
  return [...source.matchAll(/[A-Za-z_][A-Za-z_0-9]*/g)]
    .map(match => match[0]).filter(word => reserved.has(word));
}

function files(directory: string): string[] {
  return readdirSync(directory, { withFileTypes: true }).flatMap(entry => {
    const path = join(directory, entry.name);
    return entry.isDirectory() ? files(path) : entry.isFile() && path.endsWith('.ts') ? [path] : [];
  });
}

test('WGSL guard distinguishes shader tokens from TypeScript and nested comments', () => {
  const source = [
    'const target = 1;',
    'const shader = `@compute @workgroup_size(1) fn run() {',
    ' // target',
    ' /* meta /* patch */ target */',
    ' let good = 1u;',
    '}`;',
    'const message = `target patch meta`;',
    'const interpolated = `@compute fn other() { ${target + meta} let x = 1u; }`;',
  ].join('\n');
  assert.deepEqual(shaderLiterals(source, 'fixture.ts').flatMap(findReserved), []);
  const bad = shaderLiterals('const s = `@compute fn main() { var target: u32; let meta = patch; }`;', 'fixture.ts');
  assert.deepEqual(bad.flatMap(findReserved), ['target', 'meta', 'patch']);
});

test('Terra WGSL templates avoid reserved identifiers found by GPU smoke', () => {
  const root = join(process.cwd(), 'src', 'terra');
  const failures: string[] = [];
  let scanned = 0;
  for (const path of files(root)) {
    for (const shader of shaderLiterals(readFileSync(path, 'utf8'), path)) {
      scanned++;
      const words = [...new Set(findReserved(shader))];
      if (words.length) failures.push(relative(process.cwd(), path) + ': ' + words.join(', '));
    }
  }
  assert.ok(scanned > 50, 'expected to discover Terra WGSL templates');
  assert.deepEqual(failures, []);
});
