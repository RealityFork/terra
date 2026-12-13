declare const entityBrand: unique symbol;
declare const componentValue: unique symbol;

export type TerraEntity = Readonly<{
  readonly index: number;
  readonly generation: number;
  readonly [entityBrand]: never;
}>;

export interface TerraComponent<T> {
  readonly name: string;
  readonly [componentValue]: T;
}

/** Component identity is the descriptor object, independent of the diagnostic name. */
export function defineTerraComponent<T>(name: string): TerraComponent<T> {
  if (!name.trim()) throw new Error('ECS component name must not be empty');
  return Object.freeze({ name }) as TerraComponent<T>;
}

class ComponentStore {
  readonly entities: TerraEntity[] = [];
  readonly values: unknown[] = [];
  private readonly sparse: (number | undefined)[] = [];

  offset(entity: TerraEntity): number | undefined {
    const row = this.sparse[entity.index];
    return row !== undefined && this.entities[row] === entity ? row : undefined;
  }

  set(entity: TerraEntity, value: unknown): void {
    const row = this.offset(entity);
    if (row !== undefined) {
      this.values[row] = value;
    } else {
      this.sparse[entity.index] = this.entities.length;
      this.entities.push(entity);
      this.values.push(value);
    }
  }

  remove(entity: TerraEntity): boolean {
    const row = this.offset(entity);
    if (row === undefined) return false;
    const last = this.entities.length - 1;
    const moved = this.entities[last]!;
    this.entities[row] = moved;
    this.values[row] = this.values[last];
    this.sparse[moved.index] = row;
    this.entities.pop();
    this.values.pop();
    this.sparse[entity.index] = undefined;
    return true;
  }
}

interface EntityRecord {
  readonly handle: TerraEntity;
  readonly stores: Set<ComponentStore>;
}

/** Sparse-set ECS. The world owns entity identity and component membership. */
export class TerraEcsWorld {
  private readonly slots: (EntityRecord | undefined)[] = [];
  private readonly generations: number[] = [];
  private readonly free: number[] = [];
  private readonly stores = new Map<TerraComponent<unknown>, ComponentStore>();
  private readonly destroyObservers = new Set<(entity: TerraEntity) => void>();
  private closed = false;

  createEntity(): TerraEntity {
    this.assertOpen();
    const index = this.free.pop() ?? this.slots.length;
    const generation = (this.generations[index] ?? 0) + 1;
    const handle = Object.freeze({ index, generation }) as TerraEntity;
    this.generations[index] = generation;
    this.slots[index] = { handle, stores: new Set() };
    return handle;
  }

  isAlive(entity: TerraEntity): boolean {
    return !this.closed && this.slots[entity.index]?.handle === entity;
  }

  destroyEntity(entity: TerraEntity): void {
    const record = this.requireEntity(entity);
    this.slots[entity.index] = undefined;
    this.free.push(entity.index);
    for (const store of record.stores) store.remove(entity);
    const errors: unknown[] = [];
    this.notifyDestroy(entity, errors);
    if (errors.length) throw new AggregateError(errors, 'ECS entity destruction observers failed');
  }

  set<T>(entity: TerraEntity, component: TerraComponent<T>, value: NoInfer<T>): void {
    const record = this.requireEntity(entity);
    let store = this.stores.get(component);
    if (!store) {
      store = new ComponentStore();
      this.stores.set(component, store);
    }
    store.set(entity, value);
    record.stores.add(store);
  }

  /** Returns the stored value by reference. Component mutations are owned by the application. */
  get<T>(entity: TerraEntity, component: TerraComponent<T>): T | undefined {
    if (!this.isAlive(entity)) return undefined;
    const store = this.stores.get(component);
    const offset = store?.offset(entity);
    return offset === undefined ? undefined : store!.values[offset] as T;
  }

  has(entity: TerraEntity, component: TerraComponent<unknown>): boolean {
    return this.isAlive(entity) && this.stores.get(component)?.offset(entity) !== undefined;
  }

  remove(entity: TerraEntity, component: TerraComponent<unknown>): boolean {
    const record = this.requireEntity(entity);
    const store = this.stores.get(component);
    if (!store?.remove(entity)) return false;
    record.stores.delete(store);
    return true;
  }

  /** Returns a snapshot of matching handles. Membership iteration order is unspecified. */
  query(...components: readonly TerraComponent<unknown>[]): readonly TerraEntity[] {
    this.assertOpen();
    if (!components.length) {
      const result = new Array<TerraEntity>(this.slots.length - this.free.length);
      let count = 0;
      for (const slot of this.slots) if (slot) result[count++] = slot.handle;
      return result;
    }
    if (components.length === 1) return this.stores.get(components[0]!)?.entities.slice() ?? [];
    const stores: ComponentStore[] = [];
    for (const component of components) {
      const store = this.stores.get(component);
      if (!store) return [];
      stores.push(store);
    }
    let smallest = 0;
    for (let i = 1; i < stores.length; i++) {
      if (stores[i]!.entities.length < stores[smallest]!.entities.length) smallest = i;
    }
    const candidates = stores[smallest]!.entities;
    stores.splice(smallest, 1);
    const result: TerraEntity[] = [];
    candidate: for (const entity of candidates) {
      for (let i = 0; i < stores.length; i++) {
        if (stores[i]!.offset(entity) === undefined) continue candidate;
      }
      result.push(entity);
    }
    return result;
  }

  onDestroy(observer: (entity: TerraEntity) => void): () => void {
    this.assertOpen();
    this.destroyObservers.add(observer);
    return () => { this.destroyObservers.delete(observer); };
  }

  dispose(): void {
    if (this.closed) return;
    this.closed = true;
    const entities = this.slots.splice(0);
    this.stores.clear();
    this.free.length = 0;
    this.generations.length = 0;
    const errors: unknown[] = [];
    for (const record of entities) if (record) this.notifyDestroy(record.handle, errors);
    this.destroyObservers.clear();
    if (errors.length) throw new AggregateError(errors, 'ECS world disposal observers failed');
  }

  private requireEntity(entity: TerraEntity): EntityRecord {
    this.assertOpen();
    const record = this.slots[entity.index];
    if (!record || record.handle !== entity) throw new Error('Invalid or stale ECS entity');
    return record;
  }

  private assertOpen(): void {
    if (this.closed) throw new Error('ECS world is disposed');
  }

  private notifyDestroy(entity: TerraEntity, errors: unknown[]): void {
    for (const observer of [...this.destroyObservers]) {
      try { observer(entity); } catch (error) { errors.push(error); }
    }
  }
}
