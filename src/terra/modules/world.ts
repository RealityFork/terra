import type { FrameContext, Module, Scope } from '../runtime/types.ts';
import type { TerraStaticGlbRenderer } from '../renderer/static/static-glb-renderer.ts';
import { TerraWorldHierarchy, terraWorldCellKey, type TerraWorldBounds, type TerraWorldCamera, type TerraWorldNode, type TerraWorldQuality } from '../world/world-streaming-hierarchy.ts';
import { TerraWorldResidencyManager, type TerraWorldFrameBudget, type TerraWorldResidencyOptions, type TerraWorldResourceDemand } from '../world/world-residency.ts';
import type { TerraWorldPackCatalog } from '../world/world-pack.ts';
import type { TerraWorldResource } from '../world/world-residency.ts';

export type StreamingDomain = 'visual' | 'gi' | 'shadow' | 'collision' | 'simulation' | 'terrain';
export interface StreamingSource {
  readonly id: string;
  readonly bounds: TerraWorldBounds;
  readonly domains: readonly StreamingDomain[];
  readonly priority: number;
  /** Select this spatial level. Defaults to terminal cells. */
  readonly level?: number;
}
export interface WorldQueryResult<T> {
  readonly items: readonly T[];
  readonly complete: boolean;
  readonly missingRegions: readonly string[];
}
export interface WorldTileProvider {
  readonly catalog: TerraWorldPackCatalog;
  load(id: string, signal?: AbortSignal): Promise<ArrayBuffer>;
}

export interface WorldRegionAdapter<Prepared = ArrayBuffer, Domain extends StreamingDomain = 'collision' | 'simulation'> {
  readonly resources: readonly TerraWorldResource[];
  resource(node: TerraWorldNode, domain: Domain): string | undefined;
  /** Load and prepare CPU region data before the frame publishes it. */
  load(id: string, signal: AbortSignal): Promise<Prepared>;
  /** Attach prepared region data in collect. Region scope owns its instances and leases. */
  attach(id: string, data: Prepared, scope: Scope): undefined;
}

type WorldVisualOptions = {
  readonly renderer: Pick<TerraStaticGlbRenderer, 'loadWorldTile' | 'releaseWorldTile' | 'setWorldRenderCut' | 'setWorldShadowCut'>;
  readonly camera: (frame: FrameContext) => TerraWorldCamera;
  readonly quality: TerraWorldQuality;
  readonly useShadowCut?: boolean;
} | { readonly renderer?: undefined; readonly camera?: never; readonly quality?: never; readonly useShadowCut?: never };

type LoadedRegion<Prepared> = { readonly kind: 'region'; readonly value: Prepared };
type LoadedWorldResource<Prepared, Height> = LoadedRegion<Prepared> |
  { readonly kind: 'height'; readonly value: Height } |
  { readonly kind: 'tile'; readonly bytes: ArrayBuffer; readonly origin: TerraWorldBounds['min'] };

interface Tile {
  readonly scope: Scope;
  status: 'pending' | 'ready' | { readonly error: unknown };
  installed: boolean;
  loading?: Promise<void>;
}

export function createWorldStreamingModule<Prepared = ArrayBuffer, Height = ArrayBuffer>(options: WorldVisualOptions & {
  readonly id?: string;
  readonly provider: WorldTileProvider;
  readonly residency: TerraWorldResidencyOptions;
  readonly budget: TerraWorldFrameBudget;
  readonly sources?: () => readonly StreamingSource[];
  readonly prefetch?: (demands: readonly TerraWorldResourceDemand[], frame: FrameContext) => readonly TerraWorldResourceDemand[];
  readonly onTileError?: (id: string, error: unknown) => void;
  readonly regions?: WorldRegionAdapter<Prepared>;
  readonly terrain?: WorldRegionAdapter<Height, 'terrain'>;
}) {
  const { provider, renderer, regions, terrain } = options;
  const { catalog } = provider;
  const hierarchy = new TerraWorldHierarchy(catalog.nodes, catalog.root);
  const visualBlocks = renderer ? catalog.resources.filter(item => item.kind !== 'collision' && item.kind !== 'height') : [];
  const blocks = new Map(visualBlocks.map(item => [item.id, item]));
  const heightIds = new Set(terrain?.resources.map(item => item.id));
  const resources = [...visualBlocks, ...regions?.resources ?? [], ...terrain?.resources ?? []];
  const resourcesById = new Map(resources.map(item => [item.id, item]));
  const nodesByVisual = new Map(catalog.nodes.map(node => [node.visual, node]));
  const rootLevel = catalog.nodes.find(node => terraWorldCellKey(node.address) === catalog.root)!.address.level;
  let manager: TerraWorldResidencyManager<LoadedWorldResource<Prepared, Height>, Tile> | undefined;
  let renderedCut: readonly string[] = [];
  let retiring: Promise<void> = Promise.resolve();
  const resource = (node: TerraWorldNode, domain: StreamingDomain) => {
    if (domain === 'visual' || domain === 'shadow') return renderer && node.visual ? node.visual : undefined;
    if (domain === 'terrain') return terrain?.resource(node, domain);
    if (domain === 'gi') return renderer ? node.gi : undefined;
    return regions?.resource(node, domain);
  };
  const ready = (id: string): boolean => manager?.isReady(id) === true &&
    (resourcesById.get(id)?.dependencies?.every(ready) ?? true);
  const same = (a: readonly string[], b: readonly string[]) => a.length === b.length && a.every((id, i) => id === b[i]);
  const module: Module = {
    id: options.id ?? 'world',
    install({ scope, system }) {
      if (manager) throw new Error('World module is already installed');
      const owner = scope.own(new TerraWorldResidencyManager<LoadedWorldResource<Prepared, Height>, Tile>(resources, options.residency, {
        async load(item, signal) {
          const lifetime = AbortSignal.any([signal, scope.signal]);
          const block = blocks.get(item.id);
          if (block) return { kind: 'tile', origin: block.origin, bytes: await provider.load(item.id, lifetime) };
          if (heightIds.has(item.id)) return { kind: 'height', value: await terrain!.load(item.id, lifetime) };
          return { kind: 'region', value: await regions!.load(item.id, lifetime) };
        },
        integrate(item, data) {
          const tile: Tile = { scope: scope.child(item.id), status: 'pending', installed: false };
          tile.scope.task({
            async run(signal) {
              if (data.kind !== 'tile') return data;
              tile.loading = renderer!.loadWorldTile(item.id, data.bytes, { signal, origin: data.origin });
              await tile.loading;
              tile.installed = true;
              return undefined;
            },
            apply(prepared) {
              if (prepared) {
                try {
                  const attached: unknown = prepared.kind === 'height'
                    ? terrain!.attach(item.id, prepared.value, tile.scope)
                    : regions!.attach(item.id, prepared.value, tile.scope);
                  if (attached !== undefined) {
                    if (attached && typeof (attached as PromiseLike<unknown>).then === 'function') void Promise.resolve(attached).catch(() => {});
                    throw new Error('Region attachment must return undefined');
                  }
                } catch (error) {
                  tile.scope.dispose();
                  tile.status = { error };
                  return undefined;
                }
              }
              tile.status = 'ready';
              return undefined;
            },
            release() {},
            onError(error) { tile.status = { error }; return undefined; },
          });
          return tile;
        },
        integrationStatus: tile => tile.status,
        async retire(item, tile) {
          tile.scope.dispose();
          await tile.loading?.catch(() => {});
          if (tile.installed) await renderer!.releaseWorldTile(item.id);
        },
      }), value => { retiring = value.dispose(); return retiring; });
      manager = owner;
      scope.own(() => {
        manager = undefined;
        renderedCut = [];
        try { if (options.useShadowCut) renderer?.setWorldShadowCut([]); }
        finally { renderer?.setWorldRenderCut([]); }
      }, release => release());
      let cut: readonly string[] = [], shadowCut: readonly string[] = [];
      let renderedShadows: readonly string[] = [];
      let demands: readonly TerraWorldResourceDemand[] = [], forecast: readonly TerraWorldResourceDemand[] = [];
      const reported = new Set<string>();
      system({ id: 'loads', phase: 'collect', run() {
        const failures = owner.snapshot().failures;
        for (const id of reported) if (!failures.has(id)) reported.delete(id);
        for (const [id, error] of failures) if (!reported.has(id)) {
          reported.add(id);
          options.onTileError?.(id, error);
        }
        return undefined;
      } });
      system({ id: 'select', phase: 'extract', run(frame) {
        const selection = options.renderer ? hierarchy.select(options.camera(frame), options.quality) : undefined;
        const visualNodes = selection?.buildRenderCut(ready) ?? [];
        cut = visualNodes.map(node => node.visual);
        const visualCells = new Set(visualNodes.map(node => terraWorldCellKey(node.address)));
        const extra: TerraWorldResourceDemand[] = [];
        const casters = new Set(cut);
        const ids = new Set<string>();
        for (const source of options.sources?.() ?? []) {
          if (!source.id || ids.has(source.id) || !Number.isFinite(source.priority)) throw new Error('Invalid or duplicate streaming source');
          ids.add(source.id);
          for (const node of hierarchy.query(source.bounds, source.level ?? 0)) for (const domain of source.domains) {
            const id = resource(node, domain);
            if (!id || !resourcesById.has(id)) continue;
            extra.push({ id, priority: source.priority });
            if (domain === 'shadow' && ready(id)) casters.add(id);
          }
        }
        // A coarse caster already covers any requested leaf beneath it.
        for (const id of casters) {
          const address = nodesByVisual.get(id)!.address;
          for (let level = address.level + 1; level <= rootLevel; level++) {
            const scale = 2 ** (level - address.level);
            if (visualCells.has(terraWorldCellKey({ level, x: Math.floor(address.x / scale), z: Math.floor(address.z / scale) }))) {
              casters.delete(id);
              break;
            }
          }
        }
        shadowCut = [...casters];
        demands = [...selection?.demands ?? [], ...extra];
        forecast = options.prefetch?.(demands, frame) ?? [];
        return undefined;
      } });
      if (renderer) system({ id: 'publish', phase: 'render', run() {
        if (!same(cut, renderedCut)) { renderer.setWorldRenderCut(cut); renderedCut = cut; }
        if (options.useShadowCut && !same(shadowCut, renderedShadows)) {
          renderer.setWorldShadowCut(shadowCut);
          renderedShadows = shadowCut;
        }
        return undefined;
      } });
      system({ id: 'residency', phase: 'retire', run() {
        owner.advance(demands, options.budget, forecast);
        return undefined;
      } });
      return undefined;
    },
  };
  return {
    module, hierarchy,
    get renderCut() { return renderedCut.slice(); },
    settle: () => retiring,
    /** Retry a reported failure while its cell remains in demand. */
    retry: (id: string) => manager?.retry(id) ?? false,
    query(
      bounds: TerraWorldBounds, domain: StreamingDomain, level = 0,
      intersects?: (node: TerraWorldNode) => boolean,
    ): WorldQueryResult<TerraWorldNode> {
      const items: TerraWorldNode[] = [], missingRegions: string[] = [];
      for (const node of hierarchy.query(bounds, level, intersects)) {
        const id = resource(node, domain);
        if (id && ready(id)) items.push(node);
        else missingRegions.push(terraWorldCellKey(node.address));
      }
      return { items, missingRegions, complete: !missingRegions.length };
    },
  };
}
