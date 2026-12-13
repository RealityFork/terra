import { createHash } from 'node:crypto';
import { readFile, readdir, realpath, stat, writeFile } from 'node:fs/promises';
import { basename, dirname, extname, isAbsolute, relative, resolve, sep } from 'node:path';
import { pathToFileURL } from 'node:url';
import { parseStaticSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';
import { StaticMeshError } from '../src/terra/gltf/gltf-static-mesh.ts';
import { parseSkinnedSceneGLB, GltfSkinnedSceneError } from '../src/terra/gltf/animation/gltf-skinned-scene.ts';

export interface ValidatorOptions {
  uri?: string;
  format?: 'glb' | 'gltf';
  writeTimestamp?: boolean;
  maxIssues?: number;
  externalResourceFunction?: (uri: string) => Promise<Uint8Array>;
}

export interface ValidatorApi {
  validateBytes(bytes: Uint8Array, options?: ValidatorOptions): Promise<{
    issues?: { numErrors?: number; numWarnings?: number; numInfos?: number; numHints?: number };
    [key: string]: unknown;
  }>;
}

export interface TerraAttempt {
  status: 'supported' | 'expected-unsupported' | 'import-error' | 'unsupported-format';
  error?: string;
  errorType?: string;
}

export function classifyTerraFailure(error: unknown): TerraAttempt {
  const message = error instanceof Error ? error.message : String(error);
  const errorType = error instanceof Error ? error.name : 'UnknownError';
  const knownSubsetRejection =
    (error instanceof StaticMeshError || error instanceof GltfSkinnedSceneError) &&
    /unsupported|not supported|must reference a skin|at least one skin is required|outside .*supported subset|has skinning attributes|must use TRIANGLES mode|must have an indexed triangle list|supports at most one core buffer/i.test(message);
  if (knownSubsetRejection) return { status: 'expected-unsupported', error: message, errorType };
  return { status: 'import-error', error: message, errorType };
}

export async function discoverAssets(inputPath: string): Promise<string[]> {
  const absolute = resolve(inputPath);
  const details = await stat(absolute);
  if (details.isFile()) {
    if (!['.glb', '.gltf'].includes(extname(absolute).toLowerCase())) {
      throw new Error(`Input must be a .glb or .gltf file: ${absolute}`);
    }
    return [absolute];
  }
  if (!details.isDirectory()) throw new Error(`Input is neither a file nor directory: ${absolute}`);

  const files: string[] = [];
  const visit = async (directory: string): Promise<void> => {
    const entries = await readdir(directory, { withFileTypes: true });
    for (const entry of entries) {
      const path = resolve(directory, entry.name);
      if (entry.isDirectory()) await visit(path);
      else if (entry.isFile() && ['.glb', '.gltf'].includes(extname(entry.name).toLowerCase())) files.push(path);
    }
  };
  await visit(absolute);
  return files.sort();
}

export function createExternalResourceFunction(assetPath: string): (uri: string) => Promise<Uint8Array> {
  const base = resolve(dirname(assetPath));
  return async (uri: string): Promise<Uint8Array> => {
    const decoded = decodeURIComponent(uri);
    if (/^[a-z][a-z0-9+.-]*:/i.test(decoded) || decoded.startsWith('//') || decoded.startsWith('\\\\')) {
      throw new Error(`External network or non-file URI is not read: ${uri}`);
    }
    const resourcePath = resolve(base, decoded);
    const lexicalBase = await realpath(base);
    const canonicalResource = await realpath(resourcePath);
    const rel = relative(lexicalBase, canonicalResource);
    if (rel === '..' || rel.startsWith(`..${sep}`) || isAbsolute(rel)) {
      throw new Error(`External resource escapes the asset directory: ${uri}`);
    }
    return new Uint8Array(await readFile(canonicalResource));
  };
}

async function runImporter(
  importer: 'static-scene' | 'skinned-scene',
  bytes: Uint8Array,
): Promise<TerraAttempt> {
  try {
    if (importer === 'static-scene') parseStaticSceneGLB(bytes);
    else parseSkinnedSceneGLB(bytes);
    return { status: 'supported' };
  } catch (error) {
    return classifyTerraFailure(error);
  }
}

export async function compareAsset(
  assetPath: string,
  validator: ValidatorApi,
): Promise<Record<string, unknown>> {
  const absolute = resolve(assetPath);
  const bytes = new Uint8Array(await readFile(absolute));
  const extension = extname(absolute).toLowerCase();
  const format = extension === '.glb' ? 'glb' : 'gltf';

  let validatorReport: unknown;
  let validatorFailure: string | undefined;
  try {
    validatorReport = await validator.validateBytes(bytes, {
      uri: basename(absolute),
      format,
      writeTimestamp: false,
      maxIssues: 0,
      externalResourceFunction: format === 'gltf' ? createExternalResourceFunction(absolute) : undefined,
    });
  } catch (error) {
    validatorFailure = error instanceof Error ? error.message : String(error);
  }

  const terra = format === 'glb'
    ? {
      staticScene: await runImporter('static-scene', bytes),
      skinnedScene: await runImporter('skinned-scene', bytes),
    }
    : {
      staticScene: { status: 'unsupported-format', error: 'Terra import APIs under comparison accept GLB input only.' },
      skinnedScene: { status: 'unsupported-format', error: 'Terra import APIs under comparison accept GLB input only.' },
    };

  return {
    asset: basename(absolute),
    sha256: createHash('sha256').update(bytes).digest('hex'),
    format,
    validator: validatorFailure
      ? { status: 'validator-error', error: validatorFailure }
      : { status: 'completed', issues: (validatorReport as { issues?: unknown } | undefined)?.issues, report: validatorReport },
    terra,
  };
}

async function loadValidator(moduleArg: string): Promise<ValidatorApi> {
  const specifier = moduleArg.startsWith('.') || isAbsolute(moduleArg)
    ? pathToFileURL(resolve(moduleArg)).href
    : moduleArg;
  const loaded = await import(specifier) as { default?: ValidatorApi } & Partial<ValidatorApi>;
  const api = loaded.default ?? loaded;
  if (typeof api.validateBytes !== 'function') {
    throw new Error(`Validator module has no validateBytes function: ${moduleArg}`);
  }
  return api as ValidatorApi;
}

function parseArgs(argv: string[]): { assets?: string; validator?: string; report?: string; help: boolean } {
  const args: { assets?: string; validator?: string; report?: string; help: boolean } = { help: false };
  for (let index = 0; index < argv.length; index += 1) {
    const key = argv[index];
    if (key === '--help' || key === '-h') args.help = true;
    else if (key === '--assets') args.assets = argv[++index];
    else if (key === '--validator-module') args.validator = argv[++index];
    else if (key === '--report') args.report = argv[++index];
    else throw new Error(`Unknown option: ${key}`);
  }
  return args;
}

async function main(): Promise<void> {
  const args = parseArgs(process.argv.slice(2));
  if (args.help) {
    console.log('Usage: npx tsx scripts/terra-gltf-compat.ts --assets <file-or-directory> --validator-module <gltf-validator module> [--report <json-path>]');
    return;
  }
  if (!args.assets || !args.validator) {
    throw new Error('Both --assets and --validator-module are required. See docs/terra-gltf-compat.md.');
  }
  const validator = await loadValidator(args.validator);
  const paths = await discoverAssets(args.assets);
  if (paths.length === 0) throw new Error(`No .glb or .gltf assets found under ${resolve(args.assets)}`);

  const results = [];
  for (const path of paths) results.push(await compareAsset(path, validator));
  const output = {
    schema: 'terra-gltf-compat-report/v1',
    scope: 'The Khronos validator checks glTF 2.0 conformance; Terra attempts two narrow import APIs. This is not a complete glTF compatibility claim.',
    results,
  };
  const json = JSON.stringify(output, null, 2);
  if (args.report) {
    await writeFile(resolve(args.report), json + '\n', 'utf8');
    console.log(`Wrote ${results.length} comparison(s) to ${resolve(args.report)}`);
  } else {
    console.log(json);
  }

  const hasFailure = results.some((result) => {
    const validatorStatus = (result.validator as { status: string }).status;
    const issueCount = Number(((result.validator as { issues?: { numErrors?: number } }).issues)?.numErrors ?? 0);
    const terra = result.terra as Record<string, TerraAttempt>;
    return validatorStatus === 'validator-error' || issueCount > 0 ||
      Object.values(terra).some((attempt) => attempt.status === 'import-error');
  });
  if (hasFailure) process.exitCode = 1;
}

if (import.meta.url === pathToFileURL(resolve(process.argv[1] ?? '')).href) {
  main().catch((error: unknown) => {
    console.error(error instanceof Error ? error.message : String(error));
    process.exitCode = 2;
  });
}
