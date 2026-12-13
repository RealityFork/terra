import assert from 'node:assert/strict';
import test from 'node:test';
import { createTerraDirectGpuTimingProfiler } from '../src/terra/renderer/static/static-renderer-gpu-timing.ts';

function mock(enabled = true) {
  const reads: Array<{ complete: () => void; fail: (error: Error) => void; bytes: ArrayBuffer; destroyed: boolean; mapState: string; unmap(): void }> = [];
  const destroyed: string[] = [];
  let lose!: () => void;
  const lost = new Promise<void>(resolve => { lose = resolve; });
  const device = {
    features: new Set(enabled ? ['timestamp-query'] : []), limits: { maxBufferSize: 1024 }, lost,
    pushErrorScope() {}, async popErrorScope() { return null; },
    createQuerySet() { return { destroy() { destroyed.push('query'); } }; },
    createBuffer({ label, size }: GPUBufferDescriptor) {
      if (label === 'Terra timestamp resolve') return { destroy() { destroyed.push('resolve'); } };
      let complete!: () => void, fail!: (error: Error) => void;
      const promise = new Promise<void>((resolve, reject) => { complete = resolve; fail = reject; });
      const read = { complete, fail, bytes: new ArrayBuffer(Number(size)), destroyed: false, mapState: 'unmapped',
        async mapAsync() { await promise; this.mapState = 'mapped'; },
        getMappedRange() { return this.bytes; },
        unmap() { this.mapState = 'unmapped'; },
        destroy() { this.destroyed = true; destroyed.push('read'); } };
      reads.push(read);
      return read;
    },
    queue: { async onSubmittedWorkDone() {} },
  } as unknown as GPUDevice;
  const commands: string[] = [];
  const encoder = {
    resolveQuerySet() { commands.push('resolve'); },
    copyBufferToBuffer() { commands.push('copy'); },
  } as unknown as GPUCommandEncoder;
  return { device, reads, destroyed, lose, encoder, commands };
}

test('direct timestamps use two bounded slots, async samples, epoch and fence disposal', async () => {
  const m = mock();
  const profiler = await createTerraDirectGpuTimingProfiler(m.device);
  const a = profiler.begin()!, b = profiler.begin()!;
  assert.equal(profiler.begin(), undefined, 'third sample never stalls rendering');
  assert.equal(a.timestampWrites.beginningOfPassWriteIndex, 0);
  a.encodeResolve(m.encoder); b.encodeResolve(m.encoder);
  assert.deepEqual(m.commands, ['resolve', 'copy', 'resolve', 'copy']);
  a.submitted(10, 1); b.submitted(11, 1);
  const bv = new DataView(m.reads[1]!.bytes); bv.setBigUint64(0, 100n, true); bv.setBigUint64(8, 145n, true);
  m.reads[1]!.complete(); await new Promise(resolve => setTimeout(resolve, 0));
  assert.deepEqual(profiler.status.sample, { frameId: 11, sceneGeneration: 1, mode: 'direct', coverage: 'color-pass', unit: 'nanoseconds', duration: 45 });
  profiler.invalidate();
  m.reads[0]!.complete(); await new Promise(resolve => setTimeout(resolve, 0));
  assert.equal(profiler.status.sample, null, 'late old-scene sample cannot publish');
  const c = profiler.begin()!; c.cancel();
  const d = profiler.begin()!; d.cancel();
  await profiler.dispose();
  assert.equal(profiler.status.state, 'disposed');
  assert.equal(m.destroyed.length, 6);
});

test('busy skip preserves clearly identified historical sample and reports the reason', async () => {
  const m = mock();
  const profiler = await createTerraDirectGpuTimingProfiler(m.device, 1);
  const first = profiler.begin()!; first.encodeResolve(m.encoder); first.submitted(4, 2);
  const view = new DataView(m.reads[0]!.bytes); view.setBigUint64(0, 10n, true); view.setBigUint64(8, 20n, true);
  m.reads[0]!.complete(); await new Promise(resolve => setTimeout(resolve, 0));
  const occupiedA = profiler.begin()!, occupiedB = profiler.begin()!;
  assert.equal(profiler.beginLod(1, () => ({ frameId: 9, generation: 2 })), undefined);
  assert.equal(profiler.status.state, 'available');
  assert.equal(profiler.status.sample?.frameId, 4);
  assert.match(profiler.status.reason ?? '', /busy/);
  occupiedA.cancel(); occupiedB.cancel();
  await profiler.dispose();
});

test('LOD timing publishes only complete selector and color passes', async () => {
  const m = mock();
  const profiler = await createTerraDirectGpuTimingProfiler(m.device, 2);
  const frame = profiler.beginLod(2, () => ({ frameId: 8, generation: 3 }))!;
  assert.equal(frame.selectorTimestampWrites(0)?.beginningOfPassWriteIndex, 0);
  frame.selectorSubmitted();
  assert.equal(frame.selectorTimestampWrites(1)?.beginningOfPassWriteIndex, 2);
  frame.selectorSubmitted();
  assert.equal(frame.colorTimestampWrites.beginningOfPassWriteIndex, 4);
  frame.encodeResolve(m.encoder);
  frame.submitted(Promise.resolve());
  const view = new DataView(m.reads[0]!.bytes);
  [100n, 110n, 120n, 132n, 140n, 148n].forEach((value, index) => view.setBigUint64(index * 8, value, true));
  m.reads[0]!.complete();
  await new Promise(resolve => setTimeout(resolve, 0));
  assert.deepEqual(profiler.status.sample, { frameId: 8, sceneGeneration: 3, mode: 'gpu-indirect',
    coverage: 'selector-passes-and-color-pass', unit: 'nanoseconds', duration: 8,
    selectorPassCount: 2, selectorDuration: 22, selectorQueueSpan: 32 });
  await profiler.dispose();
});

test('full LOD timing requires every planned pass and reports actual stage durations', async () => {
  for (const compact of [false, true]) {
    const m = mock();
    const profiler = await createTerraDirectGpuTimingProfiler(m.device, 2, true);
    const frame = profiler.beginLod(2, () => ({ frameId: 7, generation: 3 }), true, compact)!;
    for (let index = 0; index < 2; index++) { frame.selectorTimestampWrites(index); frame.selectorSubmitted(); }
    for (const stage of ['depth', 'pyramid', 'occlusion', 'indirect'] as const) assert.ok(frame.stageTimestampWrites(stage));
    for (let index = 0; index < 2; index++) assert.ok(frame.stageTimestampWrites('composer', index));
    if (compact) for (let index = 0; index < 2; index++) assert.ok(frame.stageTimestampWrites('compaction', index));
    void frame.colorTimestampWrites;
    frame.encodeResolve(m.encoder); frame.submitted(Promise.resolve());
    const view = new DataView(m.reads[0]!.bytes);
    const passCount = 2 * (compact ? 3 : 2) + 5;
    for (let index = 0; index < passCount * 2; index++) view.setBigUint64(index * 8, BigInt(100 + index * 10), true);
    m.reads[0]!.complete(); await new Promise(resolve => setTimeout(resolve, 0));
    const sample = profiler.status.sample;
    assert.equal(sample?.coverage, 'lod-passes');
    if (sample?.coverage === 'lod-passes') {
      assert.equal(sample.depthDuration, 10); assert.equal(sample.pyramidDuration, 10);
      assert.equal(sample.occlusionDuration, 10); assert.equal(sample.indirectDuration, 10);
      assert.equal(sample.composerDuration, 20); assert.equal(sample.compactionDuration, compact ? 20 : null);
      assert.equal(sample.duration, 10); assert.equal(sample.selectorDuration, 20);
    }
    await profiler.dispose();
  }
});

test('shadow LOD timestamps publish every planned pass and reserve a distinct shadow pair', async () => {
  for (const compact of [false, true]) {
    const m = mock();
    const profiler = await createTerraDirectGpuTimingProfiler(m.device, 2, true, true);
    const frame = profiler.beginLod(2, () => ({ frameId: 12, generation: 4 }), true, compact, true)!;
    for (let i = 0; i < 2; i++) { assert.ok(frame.selectorTimestampWrites(i)); frame.selectorSubmitted(); }
    for (const stage of ['depth', 'pyramid', 'occlusion', 'indirect'] as const) assert.ok(frame.stageTimestampWrites(stage));
    for (let i = 0; i < 2; i++) assert.ok(frame.stageTimestampWrites('composer', i));
    if (compact) for (let i = 0; i < 2; i++) assert.ok(frame.stageTimestampWrites('compaction', i));
    const shadow = frame.shadowTimestampWrites!;
    const color = frame.colorTimestampWrites;
    assert.equal(shadow.endOfPassWriteIndex + 1, color.beginningOfPassWriteIndex);
    frame.encodeResolve(m.encoder); frame.submitted(Promise.resolve());
    const view = new DataView(m.reads[0]!.bytes);
    const passes = 2 * (compact ? 3 : 2) + 6;
    for (let i = 0; i < passes * 2; i++) view.setBigUint64(i * 8, BigInt(100 + i * 10), true);
    m.reads[0]!.complete(); await new Promise(resolve => setTimeout(resolve, 0));
    const sample = profiler.status.sample;
    assert.equal(sample?.coverage, 'lod-passes-and-shadow');
    if (sample?.coverage === 'lod-passes-and-shadow') {
      assert.equal(sample.shadowDuration, 10); assert.equal(sample.depthDuration, 10);
      assert.equal(sample.composerDuration, 20); assert.equal(sample.compactionDuration, compact ? 20 : null);
      assert.equal(sample.duration, 10); assert.equal(sample.frameId, 12);
    }
    await profiler.dispose();
  }
});

test('missing or duplicate shadow timestamps cannot publish a partial sample', async () => {
  for (const duplicate of [false, true]) {
    const m = mock();
    const profiler = await createTerraDirectGpuTimingProfiler(m.device, 1, true, true);
    const frame = profiler.beginLod(1, () => ({ frameId: 1, generation: 1 }), true, false, true)!;
    frame.selectorTimestampWrites(0); frame.selectorSubmitted();
    for (const stage of ['depth', 'pyramid', 'occlusion', 'indirect'] as const) frame.stageTimestampWrites(stage);
    frame.stageTimestampWrites('composer', 0);
    if (duplicate) { void frame.shadowTimestampWrites; void frame.shadowTimestampWrites; }
    void frame.colorTimestampWrites; frame.encodeResolve(m.encoder);
    assert.equal(m.commands.length, 0);
    frame.submitted(Promise.resolve()); await new Promise(resolve => setTimeout(resolve, 0));
    assert.equal(profiler.status.sample, null);
    await profiler.dispose();
  }
});

test('shadow timing reserves bounded slots only for the explicit option', async () => {
  const m = mock(); (m.device.limits as any).maxBufferSize = 1 << 20;
  const profiler = await createTerraDirectGpuTimingProfiler(m.device, 256, true, true);
  assert.equal(m.reads[0]!.bytes.byteLength, 12384);
  const frame = profiler.beginLod(256, () => ({ frameId: 1, generation: 0 }), true, true, true)!;
  for (let i = 0; i < 256; i++) { frame.selectorTimestampWrites(i); frame.selectorSubmitted(); }
  for (const stage of ['depth', 'pyramid', 'occlusion', 'indirect'] as const) frame.stageTimestampWrites(stage);
  for (let i = 0; i < 256; i++) { frame.stageTimestampWrites('composer', i); frame.stageTimestampWrites('compaction', i); }
  assert.equal(frame.shadowTimestampWrites!.beginningOfPassWriteIndex, 1544);
  assert.equal(frame.colorTimestampWrites.beginningOfPassWriteIndex, 1546);
  frame.encodeResolve(m.encoder); frame.submitted(Promise.resolve());
  const view = new DataView(m.reads[0]!.bytes);
  for (let i = 0; i < 1548; i++) view.setBigUint64(i * 8, BigInt(i), true);
  m.reads[0]!.complete(); await new Promise(resolve => setTimeout(resolve, 0));
  assert.equal(profiler.status.sample?.coverage, 'lod-passes-and-shadow');
  await profiler.dispose();
});

test('incomplete or duplicate full LOD plan is discarded, never partially published', async () => {
  const m = mock();
  const profiler = await createTerraDirectGpuTimingProfiler(m.device, 1, true);
  const frame = profiler.beginLod(1, () => ({ frameId: 1, generation: 1 }), true, false)!;
  frame.selectorTimestampWrites(0); frame.selectorSubmitted();
  frame.stageTimestampWrites('depth'); frame.stageTimestampWrites('depth');
  void frame.colorTimestampWrites; frame.encodeResolve(m.encoder);
  assert.equal(m.commands.length, 0, 'incomplete plan does not resolve queries');
  frame.submitted(Promise.resolve());
  await new Promise(resolve => setTimeout(resolve, 0));
  assert.equal(profiler.status.sample, null);
  await profiler.dispose();
});

test('full LOD plan reserves bounded query buffers only when opted in', async () => {
  const a = mock(), b = mock();
  (a.device.limits as any).maxBufferSize = (b.device.limits as any).maxBufferSize = 1 << 20;
  const partial = await createTerraDirectGpuTimingProfiler(a.device, 256);
  const full = await createTerraDirectGpuTimingProfiler(b.device, 256, true);
  assert.equal(a.reads[0]!.bytes.byteLength, 4112);
  assert.equal(b.reads[0]!.bytes.byteLength, 12368);
  await partial.dispose(); await full.dispose();
});

test('full compact timing plan supports the bounded 256-group maximum', async () => {
  const m = mock(); (m.device.limits as any).maxBufferSize = 1 << 20;
  const profiler = await createTerraDirectGpuTimingProfiler(m.device, 256, true);
  const frame = profiler.beginLod(256, () => ({ frameId: 9, generation: 4 }), true, true)!;
  for (let i = 0; i < 256; i++) { assert.ok(frame.selectorTimestampWrites(i)); frame.selectorSubmitted(); }
  for (const stage of ['depth', 'pyramid', 'occlusion', 'indirect'] as const) assert.ok(frame.stageTimestampWrites(stage));
  for (let i = 0; i < 256; i++) { assert.ok(frame.stageTimestampWrites('composer', i)); assert.ok(frame.stageTimestampWrites('compaction', i)); }
  void frame.colorTimestampWrites;
  frame.encodeResolve(m.encoder); frame.submitted(Promise.resolve());
  const bytes = new DataView(m.reads[0]!.bytes);
  for (let i = 0; i < 1546; i++) bytes.setBigUint64(i * 8, BigInt(i), true);
  m.reads[0]!.complete(); await new Promise(resolve => setTimeout(resolve, 0));
  const sample = profiler.status.sample;
  assert.equal(sample?.coverage, 'lod-passes');
  if (sample?.coverage === 'lod-passes') {
    assert.equal(sample.selectorPassCount, 256); assert.equal(sample.selectorDuration, 256);
    assert.equal(sample.composerDuration, 256); assert.equal(sample.compactionDuration, 256);
  }
  await profiler.dispose();
});

test('partial LOD abort retains slot until submitted selector work is fenced', async () => {
  const m = mock();
  let releaseFence!: () => void;
  const fence = new Promise<void>(resolve => { releaseFence = resolve; });
  (m.device.queue as any).onSubmittedWorkDone = () => fence;
  const profiler = await createTerraDirectGpuTimingProfiler(m.device, 2);
  const partial = profiler.beginLod(2, () => ({ frameId: 1, generation: 1 }))!;
  partial.selectorTimestampWrites(0); partial.selectorSubmitted(); partial.abort(); partial.abort();
  const other = profiler.beginLod(1, () => ({ frameId: 2, generation: 1 }))!;
  assert.equal(profiler.beginLod(1, () => ({ frameId: 3, generation: 1 })), undefined);
  other.abort();
  releaseFence(); await new Promise(resolve => setTimeout(resolve, 0));
  assert.ok(profiler.beginLod(1, () => ({ frameId: 4, generation: 1 })));
  assert.equal(profiler.status.sample, null, 'partial sample is never published');
  await profiler.dispose();
});

test('timestamp disposal retries a transient fence failure and retains buffers through the retry', async () => {
  const m = mock();
  let releaseFence!: () => void;
  const fence = new Promise<void>(resolve => { releaseFence = resolve; });
  let fenceRequests = 0;
  m.device.queue.onSubmittedWorkDone = () =>
    ++fenceRequests === 1 ? Promise.reject(new Error('transient fence failure')) : fence;
  const profiler = await createTerraDirectGpuTimingProfiler(m.device);

  const disposal = profiler.dispose();
  await Promise.resolve();
  assert.equal(fenceRequests, 2);
  assert.equal(m.destroyed.length, 0);

  releaseFence();
  await disposal;
  assert.equal(m.destroyed.length, 6);
});

test('rejected selector fence keeps aborted slot until confirmed device loss', async () => {
  const m = mock();
  (m.device.queue as any).onSubmittedWorkDone = () => Promise.reject(new Error('fence failure'));
  const profiler = await createTerraDirectGpuTimingProfiler(m.device, 2);
  const partial = profiler.beginLod(1, () => ({ frameId: 1, generation: 1 }))!;
  partial.selectorTimestampWrites(0); partial.selectorSubmitted(); partial.abort();
  const second = profiler.beginLod(1, () => ({ frameId: 2, generation: 1 }))!;
  await new Promise(resolve => setTimeout(resolve, 0));
  assert.equal(profiler.beginLod(1, () => ({ frameId: 3, generation: 1 })), undefined);
  second.abort();
  const disposal = profiler.dispose();
  await new Promise(resolve => setTimeout(resolve, 0));
  assert.equal(m.destroyed.length, 0, 'rejected fence is not completion');
  m.lose(); await disposal;
  assert.equal(m.destroyed.length, 6);
});

test('incomplete LOD resolve holds slot through final submitted color fence', async () => {
  const m = mock();
  let finishColor!: () => void;
  const finalFence = new Promise<void>(resolve => { finishColor = resolve; });
  const profiler = await createTerraDirectGpuTimingProfiler(m.device, 1);
  const frame = profiler.beginLod(1, () => ({ frameId: 1, generation: 1 }))!;
  frame.selectorTimestampWrites(0); frame.selectorSubmitted();
  void frame.colorTimestampWrites;
  frame.encodeResolve({ resolveQuerySet() { throw new Error('resolve failed'); } } as unknown as GPUCommandEncoder);
  frame.submitted(finalFence);
  const other = profiler.beginLod(1, () => ({ frameId: 2, generation: 1 }))!;
  await new Promise(resolve => setTimeout(resolve, 0));
  assert.equal(profiler.beginLod(1, () => ({ frameId: 3, generation: 1 })), undefined);
  finishColor(); await new Promise(resolve => setTimeout(resolve, 0));
  const reusable = profiler.beginLod(1, () => ({ frameId: 4, generation: 1 }));
  assert.ok(reusable); reusable.abort(); other.abort();
  assert.equal(profiler.status.sample, null);
  await profiler.dispose();
});

test('invalid shadow resolve holds query slot until final submitted work completes', async () => {
  const m = mock();
  let finish!: () => void;
  const finalFence = new Promise<void>(resolve => { finish = resolve; });
  const profiler = await createTerraDirectGpuTimingProfiler(m.device, 1, true, true);
  const frame = profiler.beginLod(1, () => ({ frameId: 1, generation: 1 }), true, false, true)!;
  frame.selectorTimestampWrites(0); frame.selectorSubmitted();
  for (const stage of ['depth', 'pyramid', 'occlusion', 'indirect'] as const) frame.stageTimestampWrites(stage);
  frame.stageTimestampWrites('composer', 0);
  void frame.shadowTimestampWrites; void frame.colorTimestampWrites;
  frame.encodeResolve({ resolveQuerySet() { throw new Error('resolve failed'); } } as unknown as GPUCommandEncoder);
  frame.submitted(finalFence);
  const other = profiler.beginLod(1, () => ({ frameId: 2, generation: 1 }), true, false, true)!;
  await new Promise(resolve => setTimeout(resolve, 0));
  assert.equal(profiler.beginLod(1, () => ({ frameId: 3, generation: 1 }), true, false, true), undefined);
  finish(); await new Promise(resolve => setTimeout(resolve, 0));
  const reusable = profiler.beginLod(1, () => ({ frameId: 4, generation: 1 }), true, false, true);
  assert.ok(reusable); reusable.abort(); other.abort();
  assert.equal(profiler.status.sample, null);
  await profiler.dispose();
});

test('older LOD readback failure cannot erase newer successful sample', async () => {
  const m = mock();
  const profiler = await createTerraDirectGpuTimingProfiler(m.device, 1);
  for (const frameId of [1, 2]) {
    const frame = profiler.beginLod(1, () => ({ frameId, generation: 1 }))!;
    frame.selectorTimestampWrites(0); frame.selectorSubmitted(); void frame.colorTimestampWrites;
    frame.encodeResolve(m.encoder); frame.submitted(Promise.resolve());
  }
  const view = new DataView(m.reads[1]!.bytes);
  [10n, 20n, 30n, 40n].forEach((value, index) => view.setBigUint64(index * 8, value, true));
  m.reads[1]!.complete(); await new Promise(resolve => setTimeout(resolve, 0));
  assert.equal(profiler.status.sample?.frameId, 2);
  m.reads[0]!.fail(new Error('old map rejected')); await new Promise(resolve => setTimeout(resolve, 0));
  assert.equal(profiler.status.state, 'available');
  assert.equal(profiler.status.sample?.frameId, 2);
  await profiler.dispose();
});

test('disposal waits for an in-flight map and suppresses late publication', async () => {
  const m = mock();
  const profiler = await createTerraDirectGpuTimingProfiler(m.device);
  const frame = profiler.begin()!;
  frame.encodeResolve(m.encoder);
  frame.submitted(1, 1);
  const dispose = profiler.dispose();
  await Promise.resolve();
  assert.equal(m.destroyed.length, 0);
  m.reads[0]!.complete();
  await dispose;
  assert.equal(profiler.status.state, 'disposed');
  assert.equal(profiler.status.sample, null);
  assert.equal(m.destroyed.length, 6);
});

test('device loss retires pending readback without publishing it', async () => {
  const m = mock();
  const profiler = await createTerraDirectGpuTimingProfiler(m.device);
  const frame = profiler.begin()!;
  frame.encodeResolve(m.encoder); frame.submitted(1, 1);
  m.lose(); await Promise.resolve();
  assert.equal(profiler.status.state, 'lost');
  await profiler.dispose();
  assert.equal(profiler.status.sample, null);
  assert.equal(m.destroyed.length, 6);
  m.reads[0]!.complete();
});

test('timestamp feature absent remains unavailable and creates no GPU resources', async () => {
  const m = mock(false);
  const profiler = await createTerraDirectGpuTimingProfiler(m.device);
  assert.equal(profiler.status.state, 'unavailable');
  assert.equal(profiler.begin(), undefined);
  await profiler.dispose();
  assert.equal(m.destroyed.length, 0);
});
