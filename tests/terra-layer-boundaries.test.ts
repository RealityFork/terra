import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { relative } from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';
import ts from 'typescript';

const sourceRoot = fileURLToPath(new URL('../src/', import.meta.url));

function checkImports(entry: string, allows: (path: string) => boolean): void {
  const visited = new Set<string>();

  function visit(url: URL, importer: string): void {
    const path = relative(sourceRoot, fileURLToPath(url)).replaceAll('\\', '/');
    assert.ok(allows(path), `${entry}: ${importer} must not import ${path}`);
    if (visited.has(path) || url.search === '?raw') return;
    visited.add(path);
    const source = readFileSync(url, 'utf8');
    const { importedFiles } = ts.preProcessFile(source, true, true);
    for (const { fileName } of importedFiles) {
      assert.ok(fileName.startsWith('.'), `${entry}: unexpected dependency ${fileName} in ${path}`);
      visit(new URL(fileName.replace(/\.js$/, '.ts'), url), path);
    }
    for (const [, , fileName] of source.matchAll(/\bnew URL\((['"])(\.{1,2}\/[^'"]+-worker-entry\.ts)\1,\s*import\.meta\.url\)/g)) {
      visit(new URL(fileName!, url), path);
    }
  }

  visit(new URL('../src/' + entry, import.meta.url), 'public entry');
}

test('standalone renderer keeps application layers out of its import graph', () => {
  function isRenderDependency(path: string): boolean {
    return path === 'math.ts' || (
      path.startsWith('terra/') &&
      !path.startsWith('terra/runtime/') &&
      !path.startsWith('terra/modules/') &&
      !path.startsWith('terra/ecs/') &&
      path !== 'terra/index.ts'
    );
  }

  checkImports('terra/render.ts', isRenderDependency);
});

test('runtime and native ECS can be used without importing the renderer', () => {
  const isRuntimeDependency = (path: string) => path.startsWith('terra/runtime/');
  checkImports('terra/runtime/index.ts', isRuntimeDependency);
  checkImports('terra/ecs/ecs-world.ts', path => path.startsWith('terra/ecs/'));
  checkImports('terra/modules/ecs.ts', path =>
    isRuntimeDependency(path) ||
    path.startsWith('terra/ecs/') ||
    path === 'terra/modules/ecs.ts' ||
    path === 'terra/modules/presentation.ts'
  );
});
