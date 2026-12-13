/** A scene-local handle. Destroying or replacing its instance invalidates it. */
export interface TerraProgrammaticInstanceHandle {
  readonly id: string;
  readonly generation: number;
}

export interface TerraProgrammaticInstanceCreate {
  readonly id: string;
  readonly meshIndex: number;
  readonly materialIndex: number;
  readonly worldMatrix: ArrayLike<number>;
}

export interface TerraProgrammaticInstanceUpdate {
  readonly handle: TerraProgrammaticInstanceHandle;
  readonly materialIndex?: number;
  readonly worldMatrix?: ArrayLike<number>;
}

export interface TerraProgrammaticInstanceChanges {
  readonly creates?: readonly TerraProgrammaticInstanceCreate[];
  readonly updates?: readonly TerraProgrammaticInstanceUpdate[];
  readonly removes?: readonly TerraProgrammaticInstanceHandle[];
}

export interface TerraProgrammaticSceneOptions {
  /** Reserve additional root-level instances for the direct renderer. */
  readonly instanceCapacity?: number;
}

export interface ProgrammaticInstanceRecord {
  readonly handle: TerraProgrammaticInstanceHandle;
  readonly slot: number;
  readonly meshIndex: number;
  readonly materialIndex: number;
  readonly worldMatrix: Float32Array;
}

interface PreparedChanges {
  readonly created: readonly ProgrammaticInstanceRecord[];
  readonly updated: readonly ProgrammaticInstanceRecord[];
  readonly removed: readonly ProgrammaticInstanceRecord[];
  readonly nextSlot: number;
  readonly generation: number;
  readonly free: number[];
}

function checkIndex(index: number, length: number, name: string): number {
  if (!Number.isSafeInteger(index) || index < 0 || index >= length) throw new RangeError('Invalid programmatic ' + name);
  return index;
}

/** Validates and allocates logical slots without changing the current scene. */
export class ProgrammaticInstanceSlots {
  private readonly entries = new Map<string, ProgrammaticInstanceRecord>();
  private free: number[] = [];
  private nextSlot = 0;
  private generation = 0;

  constructor(
    private readonly capacity: number,
    private readonly meshCount: number,
    private readonly materialCount: number,
  ) {}

  prepare(changes: TerraProgrammaticInstanceChanges,
    snapshotMatrix: (input: ArrayLike<number>) => Float32Array): PreparedChanges {
    if (!changes || typeof changes !== 'object') throw new Error('Invalid programmatic instance changes');
    const { creates = [], updates = [], removes = [] } = changes;
    if (![creates, updates, removes].every(Array.isArray) ||
        creates.length + updates.length + removes.length > this.capacity * 2) {
      throw new Error('Programmatic instance batch exceeds capacity');
    }
    const touched = new Set<string>();
    const requireLive = (handle: TerraProgrammaticInstanceHandle): ProgrammaticInstanceRecord => {
      const record = this.entries.get(handle?.id);
      if (!record || record.handle !== handle) throw new Error('Stale or foreign programmatic instance handle');
      if (touched.has(handle.id)) throw new Error('Duplicate programmatic instance operation');
      touched.add(handle.id);
      return record;
    };
    const removed = Array.from(removes, requireLive);
    if (this.entries.size - removed.length + creates.length > this.capacity) {
      throw new Error('Programmatic instance capacity exceeded');
    }
    const removedIds = new Set(removed.map(record => record.handle.id));
    const updated = Array.from(updates, item => {
      const record = requireLive(item?.handle);
      return {
        ...record,
        materialIndex: item.materialIndex === undefined ? record.materialIndex :
          checkIndex(item.materialIndex, this.materialCount, 'material index'),
        worldMatrix: item.worldMatrix === undefined ? record.worldMatrix : snapshotMatrix(item.worldMatrix),
      };
    });
    let { nextSlot, generation } = this;
    const free = removed.length || creates.length
      ? [...this.free, ...removed.map(record => record.slot)] : this.free;
    const newIds = new Set<string>();
    const created = Array.from(creates, item => {
      const id = item?.id;
      if (typeof id !== 'string' || !id.trim() || id.length > 256 ||
          newIds.has(id) || this.entries.has(id) && !removedIds.has(id)) {
        throw new Error('Invalid or duplicate programmatic instance ID');
      }
      if (generation >= Number.MAX_SAFE_INTEGER) throw new Error('Programmatic instance generation exhausted');
      newIds.add(id);
      return {
        handle: Object.freeze({ id, generation: ++generation }),
        slot: free.pop() ?? nextSlot++,
        meshIndex: checkIndex(item.meshIndex, this.meshCount, 'mesh index'),
        materialIndex: checkIndex(item.materialIndex, this.materialCount, 'material index'),
        worldMatrix: snapshotMatrix(item.worldMatrix),
      };
    });
    return { created, updated, removed, nextSlot, generation, free };
  }

  commit(plan: PreparedChanges): void {
    for (const record of plan.removed) this.entries.delete(record.handle.id);
    for (const record of plan.updated) this.entries.set(record.handle.id, record);
    for (const record of plan.created) this.entries.set(record.handle.id, record);
    this.nextSlot = plan.nextSlot;
    this.generation = plan.generation;
    this.free = plan.free;
  }

}
