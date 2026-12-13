export interface ViewerHiZFrameSlotLease {
  readonly slotIndex: number;
  /** Release before any GPU operation has queued writes or commands. */
  releaseUnused(): void;
  /** Transitions this encoded slot to in-flight and releases it after the queue fence settles. */
  releaseAfter(completion: PromiseLike<unknown>): Promise<void>;
}

interface SlotRecord {
  state: 'free' | 'encoded' | 'in-flight' | 'disposed';
  generation: number;
  cleaned: boolean;
}

export interface ViewerHiZFrameSlotBudget {
  readonly slotBytes: number;
  readonly totalBytes: number;
}

/** Exact logical GPU buffer-byte estimate used before allocating every slot. */
export function planViewerHiZFrameSlotBudget(
  clusterCount: number,
  mipCount: number,
  slotCount: number,
  maxTotalBytes: number,
): ViewerHiZFrameSlotBudget {
  for (const [value, label] of [
    [clusterCount, 'clusterCount'], [mipCount, 'mipCount'],
    [slotCount, 'slotCount'], [maxTotalBytes, 'maxTotalBytes'],
  ] as const) {
    if (!Number.isSafeInteger(value) || value <= 0) throw new RangeError(label + ' must be a positive safe integer');
  }
  const slotBytes = clusterCount * 72 + mipCount * 32 + 16;
  const totalBytes = slotBytes * slotCount;
  if (!Number.isSafeInteger(slotBytes) || !Number.isSafeInteger(totalBytes)) {
    throw new RangeError('Hi-Z frame slot byte estimate overflowed');
  }
  if (totalBytes > maxTotalBytes) throw new RangeError('all Hi-Z frame slots exceed maxTotalBytes');
  return Object.freeze({ slotBytes, totalBytes });
}

/**
 * Bounded lifecycle state for Hi-Z frame-local GPU buffers. A slot cannot be
 * reused until its queue completion promise settles, whether it resolves or
 * rejects (including device loss).
 */
export class ViewerHiZFrameSlotPool {
  private readonly slots: SlotRecord[];
  private disposed = false;

  constructor(
    capacity: number,
    private readonly cleanupSlot: (slotIndex: number) => void,
  ) {
    if (!Number.isSafeInteger(capacity) || capacity <= 0) {
      throw new RangeError('Hi-Z frame slot capacity must be a positive safe integer');
    }
    if (typeof cleanupSlot !== 'function') throw new TypeError('cleanupSlot must be a function');
    this.slots = Array.from({ length: capacity }, () => ({
      state: 'free',
      generation: 0,
      cleaned: false,
    }));
  }

  get capacity(): number {
    return this.slots.length;
  }

  get inUseCount(): number {
    let count = 0;
    for (const slot of this.slots) if (slot.state === 'encoded' || slot.state === 'in-flight') count += 1;
    return count;
  }

  acquire(): ViewerHiZFrameSlotLease | undefined {
    if (this.disposed) return undefined;
    const slotIndex = this.slots.findIndex((slot) => slot.state === 'free');
    if (slotIndex < 0) return undefined;
    const slot = this.slots[slotIndex]!;
    slot.state = 'encoded';
    slot.generation += 1;
    slot.cleaned = false;
    const generation = slot.generation;
    return Object.freeze({
      slotIndex,
      releaseUnused: (): void => {
        if (slot.generation !== generation || slot.state !== 'encoded') {
          throw new Error('Hi-Z frame slot lease is stale or already submitted');
        }
        if (this.disposed) {
          this.clean(slotIndex, slot);
          slot.state = 'disposed';
        } else {
          slot.state = 'free';
        }
      },
      releaseAfter: (completion: PromiseLike<unknown>): Promise<void> => {
        if (slot.generation !== generation || slot.state !== 'encoded') {
          throw new Error('Hi-Z frame slot lease is stale or already submitted');
        }
        if (completion === null || completion === undefined || typeof completion.then !== 'function') {
          throw new TypeError('completion must be a promise-like queue fence');
        }
        slot.state = 'in-flight';
        return Promise.resolve(completion).then(
          () => this.finish(slotIndex, generation),
          (error: unknown) => {
            // A rejected queue fence is terminal for this device generation; do not reuse slots.
            this.dispose();
            this.finish(slotIndex, generation);
            throw error;
          },
        );
      },
    });
  }

  /** Drop an encoded frame that will not be submitted; caller must discard its encoder. */
  discard(lease: ViewerHiZFrameSlotLease, completion: PromiseLike<unknown>): Promise<void> {
    return lease.releaseAfter(completion);
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    for (let index = 0; index < this.slots.length; index += 1) {
      const slot = this.slots[index]!;
      if (slot.state === 'free' || slot.state === 'encoded') this.clean(index, slot);
      if (slot.state !== 'in-flight') slot.state = 'disposed';
    }
  }

  private finish(slotIndex: number, generation: number): void {
    const slot = this.slots[slotIndex]!;
    if (slot.generation !== generation || slot.state !== 'in-flight') return;
    if (this.disposed) {
      this.clean(slotIndex, slot);
      slot.state = 'disposed';
    } else {
      slot.state = 'free';
    }
  }

  private clean(slotIndex: number, slot: SlotRecord): void {
    if (slot.cleaned) return;
    slot.cleaned = true;
    this.cleanupSlot(slotIndex);
  }
}
