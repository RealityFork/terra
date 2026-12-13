import { createStaticRendererGpuLifetime, type StaticRendererGpuLifetime } from './static-renderer-gpu-lifetime.ts';

/** Bounded, nonblocking timing of a submitted direct color pass. */
export interface TerraDirectGpuTimingSample {
  readonly frameId: number;
  readonly sceneGeneration: number;
  readonly mode: 'direct';
  readonly coverage: 'color-pass';
  readonly unit: 'nanoseconds';
  readonly duration: number;
}
export interface TerraLodGpuTimingSample {
  readonly frameId: number;
  readonly sceneGeneration: number;
  readonly mode: 'gpu-indirect';
  readonly coverage: 'selector-passes-and-color-pass';
  readonly unit: 'nanoseconds';
  /** Color pass only; other LOD passes are not included. */
  readonly duration: number;
  readonly selectorPassCount: number;
  readonly selectorDuration: number;
  /** First selector begin to last selector end; includes queue gaps/other work. */
  readonly selectorQueueSpan: number;
}
export interface TerraLodPassGpuTimingSample extends Omit<TerraLodGpuTimingSample, 'coverage'> {
  readonly coverage: 'lod-passes';
  readonly depthDuration: number;
  readonly pyramidDuration: number;
  readonly occlusionDuration: number;
  readonly indirectDuration: number;
  readonly composerDuration: number;
  readonly compactionDuration: number | null;
}
export interface TerraLodShadowPassGpuTimingSample extends Omit<TerraLodPassGpuTimingSample, 'coverage'> {
  readonly coverage: 'lod-passes-and-shadow';
  /** Source-geometry directional shadow depth pass only. */
  readonly shadowDuration: number;
}
export type TerraLodTimingStage = 'depth' | 'pyramid' | 'occlusion' | 'indirect' | 'composer' | 'compaction';
export type TerraDirectGpuTimingStatus =
  | { readonly state: 'disabled' | 'unavailable' | 'pending' | 'available' | 'lost' | 'disposed'; readonly reason: string | null; readonly sample: TerraDirectGpuTimingSample | TerraLodGpuTimingSample | TerraLodPassGpuTimingSample | TerraLodShadowPassGpuTimingSample | null };

interface TimingSlot {
  readonly queries: GPUQuerySet;
  readonly resolve: GPUBuffer;
  readonly readback: GPUBuffer;
  busy: boolean;
}
export interface TerraDirectGpuTimingTransaction {
  readonly timestampWrites: GPURenderPassTimestampWrites;
  encodeResolve(encoder: GPUCommandEncoder): void;
  submitted(frameId: number, generation: number): void;
  cancel(): void;
}
export interface TerraLodGpuTimingTransaction {
  readonly fullCoverage: boolean;
  readonly colorTimestampWrites: GPURenderPassTimestampWrites;
  readonly shadowTimestampWrites?: GPURenderPassTimestampWrites;
  selectorTimestampWrites(groupIndex: number): GPUComputePassTimestampWrites | undefined;
  stageTimestampWrites(stage: TerraLodTimingStage, groupIndex?: number): GPUComputePassTimestampWrites | GPURenderPassTimestampWrites | undefined;
  selectorSubmitted(): void;
  encodeResolve(encoder: GPUCommandEncoder): void;
  submitted(completion: Promise<unknown>): void;
  abort(): void;
}
export interface TerraDirectGpuTimingProfiler {
  readonly status: TerraDirectGpuTimingStatus;
  begin(): TerraDirectGpuTimingTransaction | undefined;
  beginLod(groupCount: number, metadata: () => { frameId: number; generation: number }, fullCoverage?: boolean, compact?: boolean, shadowCoverage?: boolean): TerraLodGpuTimingTransaction | undefined;
  invalidate(): void;
  dispose(): Promise<void>;
}

const QUERY_RESOLVE = 0x0200, COPY_SRC = 0x04, COPY_DST = 0x08, MAP_READ = 0x01;
const BYTES = 16;

/** Two slots; maxLodGroups reserves bounded query pairs for selector groups plus color. */
export async function createTerraDirectGpuTimingProfiler(
  device: GPUDevice, maxLodGroups = 0, fullLodCoverage = false, shadowLodCoverage = false,
  gpuLifetime: StaticRendererGpuLifetime = createStaticRendererGpuLifetime(device),
): Promise<TerraDirectGpuTimingProfiler> {
  if (!Number.isSafeInteger(maxLodGroups) || maxLodGroups < 0 || maxLodGroups > 256) throw new Error('invalid timestamp selector group cap');
  if (shadowLodCoverage && !fullLodCoverage) throw new Error('shadow timestamp coverage requires full LOD coverage');
  const maxPasses = fullLodCoverage && maxLodGroups ? maxLodGroups * 3 + 5 + Number(shadowLodCoverage) : maxLodGroups + 1;
  const queryCount = Math.max(2, maxPasses * 2);
  const slotBytes = queryCount * 8;
  const slots: TimingSlot[] = [];
  let state: TerraDirectGpuTimingStatus['state'] = 'pending';
  let reason: string | null = null;
  let sample: TerraDirectGpuTimingSample | TerraLodGpuTimingSample | TerraLodPassGpuTimingSample | TerraLodShadowPassGpuTimingSample | null = null;
  let epoch = 0, latestFrame = -1;
  let disposing = false, deviceLost = false;
  let disposal: Promise<void> | undefined;
  const pending = new Set<Promise<void>>();
  const lost = device.lost.then(() => { deviceLost = true; if (!disposing) { state = 'lost'; reason = 'WebGPU device lost'; sample = null; epoch++; } },
    () => { deviceLost = true; if (!disposing) { state = 'lost'; reason = 'WebGPU device lost'; sample = null; epoch++; } });
  const waitFenceOrLoss = gpuLifetime.waitForSafeGpuRetirement;
  const release = () => {
    for (const slot of slots) {
      try { if (slot.readback.mapState === 'mapped') slot.readback.unmap(); } catch { /* Device may be lost. */ }
      try { slot.queries.destroy(); } catch { /* Continue cleanup. */ }
      try { slot.resolve.destroy(); } catch { /* Continue cleanup. */ }
      try { slot.readback.destroy(); } catch { /* Continue cleanup. */ }
    }
  };
  if (!device.features?.has('timestamp-query')) {
    state = 'unavailable'; reason = 'timestamp-query was not enabled on this device';
  } else if (device.limits.maxBufferSize < slotBytes) {
    state = 'unavailable'; reason = 'timestamp buffers exceed device limits';
  } else {
    const owned: Array<GPUQuerySet | GPUBuffer> = [];
    let scopes = 0;
    try {
      device.pushErrorScope('out-of-memory'); scopes++;
      device.pushErrorScope('validation'); scopes++;
      for (let index = 0; index < 2; index++) {
        const queries = device.createQuerySet({ type: 'timestamp', count: queryCount, label: 'Terra GPU pass timestamps' }); owned.push(queries);
        const resolve = device.createBuffer({ label: 'Terra timestamp resolve', size: slotBytes, usage: QUERY_RESOLVE | COPY_SRC }); owned.push(resolve);
        const readback = device.createBuffer({ label: 'Terra timestamp readback', size: slotBytes, usage: COPY_DST | MAP_READ }); owned.push(readback);
        slots.push({ queries, resolve, readback, busy: false });
      }
      let failed: GPUError | null = null;
      while (scopes > 0) { scopes--; const error = await device.popErrorScope(); failed ??= error; }
      if (failed) throw new Error(failed.message);
      if (!deviceLost) { state = 'pending'; reason = 'No sampled direct frame yet'; }
    } catch (error) {
      while (scopes > 0) { scopes--; await device.popErrorScope().catch(() => undefined); }
      for (const item of owned) { try { item.destroy(); } catch { /* Continue cleanup. */ } }
      slots.length = 0;
      if (!deviceLost) { state = 'unavailable'; reason = 'Timestamp setup failed: ' + (error instanceof Error ? error.message : String(error)); }
    }
  }
  return {
    get status() { return Object.freeze({ state, reason, sample }); },
    begin() {
      if (disposing || state === 'lost' || state === 'unavailable') return undefined;
      const slot = slots.find(item => !item.busy);
      if (!slot) { reason = 'Timestamp readback slots are busy'; return undefined; }
      slot.busy = true;
      let phase: 'recording' | 'encoded' | 'submitted' | 'cancelled' = 'recording';
      const issuedEpoch = epoch;
      return {
        timestampWrites: { querySet: slot.queries, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 },
        encodeResolve(encoder) {
          if (phase !== 'recording') throw new Error('Timestamp transaction is not recording');
          encoder.resolveQuerySet(slot.queries, 0, 2, slot.resolve, 0);
          encoder.copyBufferToBuffer(slot.resolve, 0, slot.readback, 0, BYTES);
          phase = 'encoded';
        },
        submitted(frameId, generation) {
          if (phase !== 'encoded') throw new Error('Timestamp transaction has not been resolved');
          phase = 'submitted';
          const task = (async () => {
            try {
              await slot.readback.mapAsync(MAP_READ, 0, BYTES);
              if (disposing || issuedEpoch !== epoch) return;
              const data = new DataView(slot.readback.getMappedRange(0, BYTES));
              const start = data.getBigUint64(0, true), end = data.getBigUint64(8, true);
              if (end < start || end - start > BigInt(Number.MAX_SAFE_INTEGER)) throw new Error('Invalid timestamp delta');
              if (frameId > latestFrame) {
                latestFrame = frameId;
                sample = Object.freeze({ frameId, sceneGeneration: generation, mode: 'direct', coverage: 'color-pass', unit: 'nanoseconds', duration: Number(end - start) });
                state = 'available'; reason = null;
              }
            } catch (error) {
              await waitFenceOrLoss();
              if (!disposing && issuedEpoch === epoch && frameId > latestFrame) {
                latestFrame = frameId; state = 'unavailable'; sample = null;
                reason = 'Timestamp readback failed: ' + (error instanceof Error ? error.message : String(error));
              }
            } finally {
              try { if (slot.readback.mapState === 'mapped') slot.readback.unmap(); } catch { /* Device may be lost. */ }
              slot.busy = false;
            }
          })();
          pending.add(task);
          void task.finally(() => pending.delete(task));
        },
        cancel() { if (phase === 'recording' || phase === 'encoded') { phase = 'cancelled'; slot.busy = false; } },
      };
    },
    beginLod(groupCount, metadata, fullCoverage = false, compact = false, shadowCoverage = false) {
      if (disposing || state === 'lost' || state === 'unavailable' || !Number.isSafeInteger(groupCount) ||
          groupCount < 1 || groupCount > maxLodGroups || typeof metadata !== 'function' || (fullCoverage && !fullLodCoverage) || (shadowCoverage && (!fullCoverage || !shadowLodCoverage))) return undefined;
      const slot = slots.find(item => !item.busy);
      if (!slot) { reason = 'Timestamp readback slots are busy'; return undefined; }
      slot.busy = true;
      const issuedEpoch = epoch, seen = new Set<number>();
      const passCount = fullCoverage ? groupCount * (compact ? 3 : 2) + 5 + Number(shadowCoverage) : groupCount + 1;
      const colorIndex = passCount - 1;
      const bytes = passCount * 16;
      let phase: 'recording' | 'encoded' | 'submitted' | 'cancelled' = 'recording';
      let submittedSelectors = 0, colorIssued = false, invalid = false;
      const track = (task: Promise<void>) => {
        pending.add(task); void task.finally(() => pending.delete(task));
      };
      const abort = () => {
        if (phase === 'submitted' || phase === 'cancelled') return;
        phase = 'cancelled';
        if (!submittedSelectors) { slot.busy = false; return; }
        track(waitFenceOrLoss().then(() => { slot.busy = false; }));
      };
      return {
        fullCoverage,
        get shadowTimestampWrites() {
          if (!shadowCoverage) return undefined;
          const index = colorIndex - 1;
          if (phase !== 'recording' || seen.has(index)) { invalid = true; return undefined; }
          seen.add(index);
          return { querySet: slot.queries, beginningOfPassWriteIndex: index * 2, endOfPassWriteIndex: index * 2 + 1 };
        },
        get colorTimestampWrites() {
          if (phase !== 'recording' || colorIssued) invalid = true;
          colorIssued = true;
          return { querySet: slot.queries, beginningOfPassWriteIndex: colorIndex * 2, endOfPassWriteIndex: colorIndex * 2 + 1 };
        },
        selectorTimestampWrites(groupIndex) {
          if (phase !== 'recording' || !Number.isSafeInteger(groupIndex) || groupIndex < 0 ||
              groupIndex >= groupCount || seen.has(groupIndex)) { invalid = true; return undefined; }
          seen.add(groupIndex);
          return { querySet: slot.queries, beginningOfPassWriteIndex: groupIndex * 2, endOfPassWriteIndex: groupIndex * 2 + 1 };
        },
        stageTimestampWrites(stage, groupIndex) {
          if (!fullCoverage || phase !== 'recording') { invalid = true; return undefined; }
          const fixed = { depth: 0, pyramid: 1, occlusion: 2, indirect: 3 } as const;
          let index: number;
          if (stage === 'composer' || stage === 'compaction') {
            if (!Number.isSafeInteger(groupIndex) || groupIndex! < 0 || groupIndex! >= groupCount || (stage === 'compaction' && !compact)) { invalid = true; return undefined; }
            index = groupCount + 4 + (stage === 'compaction' ? groupCount : 0) + groupIndex!;
          } else {
            if (!Object.prototype.hasOwnProperty.call(fixed, stage) || groupIndex !== undefined) { invalid = true; return undefined; }
            index = groupCount + fixed[stage as keyof typeof fixed];
          }
          if (seen.has(index)) { invalid = true; return undefined; }
          seen.add(index);
          return { querySet: slot.queries, beginningOfPassWriteIndex: index * 2, endOfPassWriteIndex: index * 2 + 1 };
        },
        selectorSubmitted() { submittedSelectors++; if (submittedSelectors > groupCount) invalid = true; },
        encodeResolve(encoder) {
          if (phase !== 'recording' || invalid || seen.size !== colorIndex || submittedSelectors !== groupCount || !colorIssued) { invalid = true; return; }
          try {
            encoder.resolveQuerySet(slot.queries, 0, passCount * 2, slot.resolve, 0);
            encoder.copyBufferToBuffer(slot.resolve, 0, slot.readback, 0, bytes);
            phase = 'encoded';
          } catch { invalid = true; }
        },
        submitted(completion) {
          if (phase === 'cancelled' || phase === 'submitted') return;
          if (phase !== 'encoded' || invalid) {
            phase = 'submitted';
            track((async () => {
              try { await Promise.race([completion, lost]); } catch { await waitFenceOrLoss(); }
              slot.busy = false;
            })());
            return;
          }
          phase = 'submitted';
          let identity: { frameId: number; generation: number } | undefined;
          try { identity = metadata(); } catch { /* Invalid metadata is discarded after the fence. */ }
          const task = (async () => {
            try {
              await Promise.race([completion, lost]);
              if (deviceLost || disposing || issuedEpoch !== epoch) return;
              await slot.readback.mapAsync(MAP_READ, 0, bytes);
              if (disposing || issuedEpoch !== epoch) return;
              const data = new DataView(slot.readback.getMappedRange(0, bytes));
              let selectorDuration = 0;
              let first = 0n, last = 0n;
              for (let index = 0; index < groupCount; index++) {
                const start = data.getBigUint64(index * 16, true), end = data.getBigUint64(index * 16 + 8, true);
                if (end < start || end - start > BigInt(Number.MAX_SAFE_INTEGER)) throw new Error('Invalid selector timestamp delta');
                selectorDuration += Number(end - start);
                if (!index) first = start;
                last = end;
              }
              const colorStart = data.getBigUint64(colorIndex * 16, true), colorEnd = data.getBigUint64(colorIndex * 16 + 8, true);
              if (last < first || colorEnd < colorStart || last - first > BigInt(Number.MAX_SAFE_INTEGER) ||
                  colorEnd - colorStart > BigInt(Number.MAX_SAFE_INTEGER) || !Number.isSafeInteger(selectorDuration)) {
                throw new Error('Invalid LOD timestamp values');
              }
              if (!identity) throw new Error('Missing timing frame identity');
              const { frameId, generation } = identity;
              if (!Number.isSafeInteger(frameId) || frameId < 1 || !Number.isSafeInteger(generation) || generation < 0) throw new Error('Invalid timing frame identity');
              if (frameId > latestFrame) {
                const common = { frameId, sceneGeneration: generation, mode: 'gpu-indirect' as const,
                  unit: 'nanoseconds' as const, duration: Number(colorEnd - colorStart),
                  selectorPassCount: groupCount, selectorDuration, selectorQueueSpan: Number(last - first) };
                if (fullCoverage) {
                  const durationAt = (index: number): number => {
                    const start = data.getBigUint64(index * 16, true), end = data.getBigUint64(index * 16 + 8, true);
                    if (end < start || end - start > BigInt(Number.MAX_SAFE_INTEGER)) throw new Error('Invalid LOD pass timestamp');
                    return Number(end - start);
                  };
                  let composerDuration = 0, compactionDuration = 0;
                  for (let index = 0; index < groupCount; index++) {
                    composerDuration += durationAt(groupCount + 4 + index);
                    if (compact) compactionDuration += durationAt(groupCount * 2 + 4 + index);
                  }
                  if (!Number.isSafeInteger(composerDuration) || !Number.isSafeInteger(compactionDuration)) throw new Error('LOD pass duration exceeds safe integer');
                  const stages = { depthDuration: durationAt(groupCount), pyramidDuration: durationAt(groupCount + 1),
                    occlusionDuration: durationAt(groupCount + 2), indirectDuration: durationAt(groupCount + 3),
                    composerDuration, compactionDuration: compact ? compactionDuration : null };
                  sample = shadowCoverage
                    ? Object.freeze({ ...common, ...stages, coverage: 'lod-passes-and-shadow', shadowDuration: durationAt(colorIndex - 1) })
                    : Object.freeze({ ...common, ...stages, coverage: 'lod-passes' });
                } else sample = Object.freeze({ ...common, coverage: 'selector-passes-and-color-pass' });
                latestFrame = frameId;
                state = 'available'; reason = null;
              }
            } catch (error) {
              await waitFenceOrLoss();
              if (!disposing && issuedEpoch === epoch && identity && identity.frameId > latestFrame) {
                latestFrame = identity.frameId; state = 'unavailable'; sample = null;
                reason = 'LOD timestamp readback failed: ' + (error instanceof Error ? error.message : String(error)); }
            } finally {
              try { if (slot.readback.mapState === 'mapped') slot.readback.unmap(); } catch { /* Device may be lost. */ }
              slot.busy = false;
            }
          })();
          track(task);
        },
        abort,
      };
    },
    invalidate() { epoch++; latestFrame = -1; sample = null; if (state === 'available') { state = 'pending'; reason = 'No sampled frame for this scene'; } },
    dispose() {
      if (disposal) return disposal;
      disposing = true; epoch++; state = 'disposed'; sample = null; reason = 'Renderer disposed';
      disposal = (async () => {
        await Promise.all([waitFenceOrLoss(), Promise.race([Promise.allSettled([...pending]), lost])]);
        release();
      })();
      return disposal;
    },
  };
}
