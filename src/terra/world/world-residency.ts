export interface TerraWorldResource {
  readonly id: string;
  /** Conservative logical charges, including peak preparation while the resource is admitted. */
  readonly cpuBytes: number;
  readonly gpuBytes: number;
  readonly uploadBytes: number;
  readonly dependencies?: readonly string[];
}

export interface TerraWorldResourceDemand {
  readonly id: string;
  /** Higher values are admitted first. Multiple consumers share the highest priority. */
  readonly priority: number;
}

export interface TerraWorldResidencyOptions {
  readonly maxCpuBytes: number;
  readonly maxGpuBytes: number;
  readonly maxConcurrentLoads: number;
}

export interface TerraWorldFrameBudget {
  readonly uploadBytes: number;
  readonly integrations: number;
  readonly loadStarts: number;
}

export interface TerraWorldResourceAdapter<Prepared, Ready> {
  load(resource: TerraWorldResource, signal: AbortSignal): Promise<Prepared>;
  /** Called in advance(). Return a usable value, or an in-progress value tracked by integrationStatus. */
  integrate(resource: TerraWorldResource, data: Prepared, dependencies: ReadonlyMap<string, Ready>): Ready;
  /** Optional frame-boundary check for integrations that finish asynchronously. */
  integrationStatus?(value: Ready): 'pending' | 'ready' | { readonly error: unknown };
  /** Release a staged payload abandoned before integration. Must complete synchronously. */
  discard?(resource: TerraWorldResource, data: Prepared): void;
  /** Resolve only once the resource is safe to free or reuse, including GPU submissions. */
  retire(resource: TerraWorldResource, value: Ready): void | Promise<void>;
}

type Entry<Prepared, Ready> =
  | { readonly phase: 'loading'; readonly controller: AbortController }
  | { readonly phase: 'staged'; readonly data: Prepared }
  | { readonly phase: 'integrating' | 'resident' | 'retiring'; readonly value: Ready };

type Resource = TerraWorldResource & { readonly dependencies: readonly string[] };

function validBudget(value: number): boolean {
  return Number.isSafeInteger(value) && value >= 0;
}

export function validateTerraWorldResourceDependencies(resources: ReadonlyMap<string, TerraWorldResource>): void {
  const outstanding = new Map<string, number>();
  const dependents = new Map<string, string[]>();
  const ready: string[] = [];
  for (const { id, dependencies = [] } of resources.values()) {
    outstanding.set(id, dependencies.length);
    if (dependencies.length === 0) ready.push(id);
    for (const dependency of dependencies) {
      if (!resources.has(dependency)) throw new RangeError('Unknown world resource dependency ' + dependency);
      const owners = dependents.get(dependency) ?? [];
      owners.push(id);
      dependents.set(dependency, owners);
    }
  }
  for (let index = 0; index < ready.length; index += 1) {
    for (const owner of dependents.get(ready[index]!) ?? []) {
      const remaining = outstanding.get(owner)! - 1;
      outstanding.set(owner, remaining);
      if (remaining === 0) ready.push(owner);
    }
  }
  if (ready.length !== resources.size) throw new RangeError('Cyclic world resource dependencies');
}

/** A loader-independent owner for visual, GI, physics and other world resource requests. */
export class TerraWorldResidencyManager<Prepared, Ready> {
  readonly #resources = new Map<string, Resource>();
  readonly #entries = new Map<string, Entry<Prepared, Ready>>();
  readonly #failures = new Map<string, unknown>();
  readonly #forecastFailures = new Set<string>();
  readonly #dependentCounts = new Map<string, number>();
  readonly #jobs = new Set<Promise<void>>();
  readonly #adapter: TerraWorldResourceAdapter<Prepared, Ready>;
  readonly #options: TerraWorldResidencyOptions;
  #cpuBytes = 0;
  #gpuBytes = 0;
  #loading = 0;
  #closed?: Promise<void>;

  constructor(resources: readonly TerraWorldResource[], options: TerraWorldResidencyOptions, adapter: TerraWorldResourceAdapter<Prepared, Ready>) {
    if (!validBudget(options.maxCpuBytes) || !validBudget(options.maxGpuBytes) ||
        !validBudget(options.maxConcurrentLoads) || options.maxConcurrentLoads === 0) {
      throw new RangeError('Invalid world residency budgets');
    }
    this.#adapter = adapter;
    this.#options = { ...options };
    for (const resource of resources) {
      const dependencies = [...(resource.dependencies ?? [])];
      if (!resource.id || this.#resources.has(resource.id) ||
          ![resource.cpuBytes, resource.gpuBytes, resource.uploadBytes].every(validBudget) ||
          dependencies.length !== new Set(dependencies).size) {
        throw new RangeError('Invalid or duplicate world resource ' + resource.id);
      }
      this.#resources.set(resource.id, Object.freeze({ ...resource, dependencies: Object.freeze(dependencies) }));
    }
    validateTerraWorldResourceDependencies(this.#resources);
  }

  isReady(id: string): boolean {
    return this.#entries.get(id)?.phase === 'resident';
  }

  get(id: string): Ready | undefined {
    const entry = this.#entries.get(id);
    return entry?.phase === 'resident' ? entry.value : undefined;
  }

  retry(id: string): boolean {
    if (this.#closed || this.#entries.get(id)?.phase === 'retiring') return false;
    return this.#failures.delete(id) || this.#forecastFailures.delete(id);
  }

  snapshot() {
    const phases = { loading: 0, staged: 0, resident: 0, retiring: 0 };
    const bytes = {
      reserved: { cpuBytes: 0, gpuBytes: 0 },
      resident: { cpuBytes: 0, gpuBytes: 0 },
      retiring: { cpuBytes: 0, gpuBytes: 0 },
    };
    for (const [id, { phase }] of this.#entries) {
      phases[phase === 'integrating' ? 'staged' : phase] += 1;
      const resource = this.#resources.get(id)!;
      const charge = bytes[phase === 'loading' || phase === 'staged' || phase === 'integrating' ? 'reserved' : phase];
      charge.cpuBytes += resource.cpuBytes;
      charge.gpuBytes += resource.gpuBytes;
    }
    return { phases, bytes, cpuBytes: this.#cpuBytes, gpuBytes: this.#gpuBytes, failures: new Map(this.#failures) };
  }

  /** Forecast loads use spare slots, while current demands take priority for loading and integration. */
  advance(demands: readonly TerraWorldResourceDemand[], budget: TerraWorldFrameBudget,
    prefetch: readonly TerraWorldResourceDemand[] = []) {
    if (this.#closed) throw new Error('World residency is disposed');
    if (![budget.uploadBytes, budget.integrations, budget.loadStarts].every(validBudget)) {
      throw new RangeError('Invalid world streaming frame budget');
    }
    const required = this.#expand(demands);
    const forecast = this.#expand(prefetch);
    for (const id of required.keys()) forecast.delete(id);
    if (forecast.size) {
      let cpuBytes = 0, gpuBytes = 0;
      for (const id of [...required.keys(), ...forecast.keys()]) {
        const resource = this.#resources.get(id)!;
        cpuBytes += resource.cpuBytes;
        gpuBytes += resource.gpuBytes;
      }
      // Leave room for the current working set even if some of it has not started loading.
      if (cpuBytes > this.#options.maxCpuBytes || gpuBytes > this.#options.maxGpuBytes) forecast.clear();
    }
    for (const id of this.#forecastFailures) if (!forecast.has(id)) this.#forecastFailures.delete(id);
    const wanted = forecast.size ? new Map([...required, ...forecast]) : required;
    this.#retireUnused(wanted);
    const byPriority = (a: [string, number], b: [string, number]) => b[1] - a[1];
    const currentOrder = [...required].sort(byPriority);
    const ordered = forecast.size ? currentOrder.concat([...forecast].sort(byPriority)) : currentOrder;
    let uploadedBytes = 0;
    let integrated = 0;
    let started = 0;
    for (const [id] of ordered) {
      const entry = this.#entries.get(id);
      const resource = this.#resources.get(id)!;
      if (entry?.phase === 'integrating') {
        let status;
        try { status = this.#adapter.integrationStatus!(entry.value); }
        catch (error) { status = { error }; }
        if (status === 'ready') this.#entries.set(id, { phase: 'resident', value: entry.value });
        else if (status !== 'pending') this.#retire(resource, entry.value, { error: status.error, speculative: forecast.has(id) });
        continue;
      }
      if (entry?.phase !== 'staged' || integrated >= budget.integrations ||
          resource.uploadBytes > budget.uploadBytes - uploadedBytes) continue;
      const dependencies = new Map(resource.dependencies.map(id => [id, this.get(id)!]));
      integrated += 1;
      uploadedBytes += resource.uploadBytes;
      try {
        const value = this.#adapter.integrate(resource, entry.data, dependencies);
        this.#entries.set(id, { phase: this.#adapter.integrationStatus ? 'integrating' : 'resident', value });
      } catch (error) {
        this.#discard(resource, entry.data);
        this.#markLoadFailure(id, error, forecast.has(id));
        this.#release(resource);
      }
    }
    let forecastLoading = 0;
    for (const id of forecast.keys()) if (this.#entries.get(id)?.phase === 'loading') forecastLoading += 1;
    for (const [id] of ordered) {
      if (started >= budget.loadStarts || this.#loading >= this.#options.maxConcurrentLoads) break;
      if (this.#entries.has(id) || this.#failures.has(id) || this.#forecastFailures.has(id)) continue;
      const speculative = forecast.has(id);
      if (speculative && (forecastLoading >= 1 || this.#loading + 1 >= this.#options.maxConcurrentLoads)) continue;
      const resource = this.#resources.get(id)!;
      if (resource.cpuBytes > this.#options.maxCpuBytes - this.#cpuBytes ||
          resource.gpuBytes > this.#options.maxGpuBytes - this.#gpuBytes ||
          !resource.dependencies.every(id => this.isReady(id))) continue;
      this.#load(resource, speculative);
      if (speculative) forecastLoading += 1;
      started += 1;
    }
    return { started, integrated, uploadedBytes };
  }

  #expand(demands: readonly TerraWorldResourceDemand[]): Map<string, number> {
    const wanted = new Map<string, number>();
    const pending = [...demands];
    while (pending.length) {
      const { id, priority } = pending.pop()!;
      const resource = this.#resources.get(id);
      if (!resource || !Number.isFinite(priority)) throw new RangeError('Invalid world resource demand ' + id);
      if ((wanted.get(id) ?? -Infinity) >= priority) continue;
      wanted.set(id, priority);
      for (const dependency of resource.dependencies) pending.push({ id: dependency, priority });
    }
    return wanted;
  }

  #track(job: Promise<void>): void {
    this.#jobs.add(job);
    void job.then(() => this.#jobs.delete(job));
  }

  #markLoadFailure(id: string, error: unknown, speculative: boolean): void {
    if (speculative) this.#forecastFailures.add(id);
    else this.#failures.set(id, error);
  }

  #load(resource: Resource, speculative: boolean): void {
    const controller = new AbortController();
    const { id } = resource;
    this.#entries.set(id, { phase: 'loading', controller });
    this.#cpuBytes += resource.cpuBytes;
    this.#gpuBytes += resource.gpuBytes;
    for (const dependency of resource.dependencies) {
      this.#dependentCounts.set(dependency, (this.#dependentCounts.get(dependency) ?? 0) + 1);
    }
    this.#loading += 1;
    const job = Promise.resolve().then(() => this.#adapter.load(resource, controller.signal)).then(data => {
      if (controller.signal.aborted) {
        this.#discard(resource, data);
        this.#release(resource);
      } else {
        this.#entries.set(id, { phase: 'staged', data });
      }
    }, error => {
      if (!controller.signal.aborted) this.#markLoadFailure(id, error, speculative);
      this.#release(resource);
    }).finally(() => { this.#loading -= 1; });
    this.#track(job);
  }

  #discard(resource: Resource, data: Prepared): void {
    try { this.#adapter.discard?.(resource, data); }
    catch (error) { this.#failures.set(resource.id, error); }
  }

  #release(resource: Resource): void {
    this.#entries.delete(resource.id);
    this.#cpuBytes -= resource.cpuBytes;
    this.#gpuBytes -= resource.gpuBytes;
    for (const dependency of resource.dependencies) {
      const count = this.#dependentCounts.get(dependency)! - 1;
      if (count === 0) this.#dependentCounts.delete(dependency);
      else this.#dependentCounts.set(dependency, count);
    }
  }

  #retire(resource: Resource, value: Ready, failure?: { error: unknown; speculative: boolean }): void {
    this.#entries.set(resource.id, { phase: 'retiring', value });
    this.#track(Promise.resolve().then(() => this.#adapter.retire(resource, value)).then(() => {
      this.#release(resource);
      if (failure) this.#markLoadFailure(resource.id, failure.error, failure.speculative);
    }, error => { this.#failures.set(resource.id, error); }));
  }

  #retireUnused(wanted: ReadonlyMap<string, number>): void {
    for (const id of this.#failures.keys()) {
      if (!wanted.has(id) && this.#entries.get(id)?.phase !== 'retiring') this.#failures.delete(id);
    }
    for (const [id, entry] of this.#entries) {
      if (wanted.has(id)) continue;
      const resource = this.#resources.get(id)!;
      if (entry.phase === 'loading') {
        entry.controller.abort();
      } else if (entry.phase === 'staged') {
        this.#discard(resource, entry.data);
        this.#release(resource);
      } else if ((entry.phase === 'resident' || entry.phase === 'integrating') && !this.#dependentCounts.has(id)) {
        this.#retire(resource, entry.value);
      }
    }
  }

  dispose(): Promise<void> {
    this.#closed ??= Promise.resolve().then(() => this.#drain());
    return this.#closed;
  }

  async #drain(): Promise<void> {
    while (this.#entries.size) {
      const before = this.#entries.size;
      this.#retireUnused(new Map());
      if (this.#jobs.size) {
        await Promise.all(this.#jobs);
      } else if (before === this.#entries.size) {
        throw new Error('World resource retirement did not complete', { cause: [...this.#failures.values()] });
      }
    }
  }
}
