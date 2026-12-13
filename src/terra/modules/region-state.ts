export interface RegionObject<T> {
  readonly id: string;
  readonly value: T;
}

/** Session-owned logical snapshots. Runtime handles and GPU resources stay in region scopes. */
export function createRegionStateStore<T>(clone: (state: T) => T = state => structuredClone(state)) {
  const changes = new Map<string, { value: T } | null>();
  return {
    save(id: string, state: T): void { changes.set(id, { value: clone(state) }); },
    remove(id: string): void { changes.set(id, null); },
    restore(source: readonly RegionObject<T>[]): readonly RegionObject<T>[] {
      const seen = new Set<string>();
      const result: RegionObject<T>[] = [];
      for (const { id, value } of source) {
        if (!id || seen.has(id)) throw new Error('Invalid or duplicate logical object ID');
        seen.add(id);
        const change = changes.get(id);
        if (change !== null) result.push({ id, value: clone(change ? change.value : value) });
      }
      return result;
    },
  };
}
