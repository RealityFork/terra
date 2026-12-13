export interface RenderHandle { readonly id: string; readonly generation: number }
export interface PresentationCreate<T> { readonly handle: RenderHandle; readonly data: Readonly<T> }
export interface PresentationUpdate<T> { readonly handle: RenderHandle; readonly data: Readonly<Partial<T>> }
export interface PresentationRemove { readonly handle: RenderHandle }
export interface PresentationBatch<T> {
  readonly creates: readonly PresentationCreate<T>[];
  readonly updates: readonly PresentationUpdate<T>[];
  readonly removes: readonly PresentationRemove[];
}

/** Generation-safe dirty queue for native renderer payloads. The sink validates a complete batch before publishing it. */
export function createPresentationBuffer<T extends object>(sink: {
  validate(batch: PresentationBatch<T>): undefined;
  publish(batch: PresentationBatch<T>): undefined;
}) {
  const current = new Map<string, RenderHandle>();
  const creates = new Map<RenderHandle, T>();
  const updates = new Map<RenderHandle, Partial<T>>();
  const removes = new Set<RenderHandle>();
  let generation = 0;
  let publishing = false;
  function assertWritable() {
    if (publishing) throw new Error('Cannot mutate a presentation while publishing it');
  }
  const valid = (ref: RenderHandle) => current.get(ref.id) === ref;
  function remove(ref: RenderHandle) {
    assertWritable();
    if (!valid(ref)) throw new Error('Stale presentation handle');
    current.delete(ref.id);
    updates.delete(ref);
    if (!creates.delete(ref)) removes.add(ref);
  }
  function flush(): boolean {
    assertWritable();
    if (!creates.size && !updates.size && !removes.size) return false;
    const batch: PresentationBatch<T> = Object.freeze({
      creates: Object.freeze([...creates].map(([handle, data]) => Object.freeze({ handle, data: Object.freeze({ ...data }) }))),
      updates: Object.freeze([...updates].map(([handle, data]) => Object.freeze({ handle, data: Object.freeze({ ...data }) }))),
      removes: Object.freeze([...removes].map(handle => Object.freeze({ handle }))),
    });
    function assertSync(result: unknown) {
      if (result === undefined) return;
      if (result && typeof (result as PromiseLike<unknown>).then === 'function') void Promise.resolve(result).catch(() => {});
      throw new Error('Presentation sink must return undefined synchronously');
    }
    publishing = true;
    try {
      assertSync(sink.validate(batch));
      assertSync(sink.publish(batch));
      creates.clear(); updates.clear(); removes.clear();
      return true;
    } finally { publishing = false; }
  }
  return {
    create(id: string, data: T): RenderHandle {
      assertWritable();
      if (!id || current.has(id)) throw new Error('Invalid or duplicate presentation ID');
      const ref = Object.freeze({ id, generation: ++generation });
      current.set(id, ref);
      creates.set(ref, { ...data });
      return ref;
    },
    update(ref: RenderHandle, patch: Partial<T>): void {
      assertWritable();
      if (!valid(ref)) throw new Error('Stale presentation handle');
      const create = creates.get(ref);
      if (create) Object.assign(create, patch);
      else updates.set(ref, { ...updates.get(ref), ...patch });
    },
    remove, flush, valid,
  };
}
