import assert from 'node:assert/strict';
import test from 'node:test';
import { Node } from '../src/terra/scene/scene-graph.ts';
import { prepareDrawModel } from '../src/terra/renderer/static/static-renderer-draw-model.ts';
import { createTerraModelUniformWriter } from '../src/terra/renderer/static/static-renderer-model-uniform-writer.ts';
import type { ActiveScene, DrawPrimitive } from '../src/terra/renderer/static/static-renderer-state.ts';

(globalThis as unknown as Record<string,unknown>).GPUBufferUsage ??= { COPY_DST:8 };
const identity = () => new Float32Array([1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]);
const buffer = () => ({ size:144, usage:8 }) as GPUBuffer;
function fixture(maxEntries=16) {
  const events:string[] = [], written:number[][] = [];
  let failWrite = false, failPack = false;
  const queue = { writeBuffer(_target:GPUBuffer,_offset:number,data:AllowSharedBufferSource,at=0,size?:number) {
    events.push('write');
    if (failWrite) throw Error('write failed');
    written.push(Array.from(new Float32Array(data as ArrayBuffer,at,(size ?? 0)/4)));
  } } as Pick<GPUQueue,'writeBuffer'>;
  let packs=0;
  const writer = createTerraModelUniformWriter(queue, model => {
    packs++; events.push('pack'); if (failPack) throw Error('pack failed');
    const out = new Float32Array(36); out.set(model); out[16]=42; out[32]=model[0]!<0?-1:1; out[35]=1; return out;
  }, maxEntries);
  return {writer,events,written,get packs(){return packs;},
    failWrite(value:boolean){failWrite=value;},failPack(value:boolean){failPack=value;}};
}
test('writes each buffer initially, skips only identical f32 bytes and retains private snapshots', () => {
  const t=fixture(), a=buffer(), b=buffer(), m=identity();
  assert.equal(t.writer.write(a,m),'written');
  assert.equal(t.writer.write(a,m),'unchanged');
  assert.equal(t.writer.write(b,m),'written');
  assert.equal(t.packs,2);assert.equal(t.written.length,2);
  m[12]=7; assert.equal(t.writer.write(a,m),'written');
  m[12]=0; assert.equal(t.writer.write(a,m),'written', 'caller mutation does not mutate cached snapshot');
  m[1]=-0; assert.equal(t.writer.write(a,m),'written', 'negative zero is bit-distinct');
  assert.equal(t.writer.write(a,m),'unchanged');
  assert.equal(t.written.at(-1)![16],42);
});
test('queue writes remain ordered across render submits and cancelled encoder work', () => {
  const t=fixture(), target=buffer(), a=identity(), b=identity();b[12]=2;
  t.writer.write(target,a);t.events.push('submit A');
  t.writer.write(target,b);t.events.push('encoder B discarded');
  assert.equal(t.writer.write(target,b),'unchanged','write was queued despite discarded encoder');
  t.events.push('submit C');
  assert.deepEqual(t.events,['pack','write','submit A','pack','write','encoder B discarded','submit C']);
});
test('failed pack or write invalidates previous cache and forces retry', () => {
  const t=fixture(), target=buffer(), a=identity(), b=identity();b[12]=3;
  t.writer.write(target,a);t.failPack(true);
  assert.throws(()=>t.writer.write(target,b),/pack failed/);
  t.failPack(false);assert.equal(t.writer.write(target,a),'written');
  t.failWrite(true);assert.throws(()=>t.writer.write(target,b),/write failed/);
  t.failWrite(false);assert.equal(t.writer.write(target,a),'written');
});
test('foreign writers and asynchronous GPU failures must explicitly invalidate', () => {
  const t=fixture(), a=buffer(), b=buffer(), model=identity();
  t.writer.write(a,model);t.writer.write(b,model);
  t.writer.invalidate(a);assert.equal(t.writer.write(a,model),'written');assert.equal(t.writer.write(b,model),'unchanged');
  t.writer.invalidateAll();assert.equal(t.writer.write(a,model),'written');assert.equal(t.writer.write(b,model),'written');
});
test('bounded cache bypasses extra buffers without changing write behavior', () => {
  const t=fixture(1),a=buffer(),b=buffer(),m=identity();
  assert.equal(t.writer.write(a,m),'written');assert.equal(t.writer.write(a,m),'unchanged');
  assert.equal(t.writer.write(b,m),'written');assert.equal(t.writer.write(b,m),'written');
  t.writer.invalidate(a);assert.equal(t.writer.write(b,m),'written');assert.equal(t.writer.write(b,m),'unchanged');
  assert.throws(()=>fixture(4097),/configuration/);
});
test('rejects invalid matrices and buffers before any queue write', () => {
  const t=fixture(),m=identity();m[2]=NaN;
  assert.throws(()=>t.writer.write(buffer(),m),/finite/);
  assert.throws(()=>t.writer.write({size:144,usage:0} as GPUBuffer,identity()),/COPY_DST/);
  assert.throws(()=>t.writer.write(buffer(),new Float32Array(15)),/16 finite/);
  assert.deepEqual(t.events,[]);
});

test('shadow and color share one model upload per submission and recompute after rebasing', () => {
  const models: number[][] = [];
  const device = {
    queue: { writeBuffer(_buffer: GPUBuffer, _offset: number, data: ArrayBuffer, byteOffset: number, size: number) {
      models.push(Array.from(new Float32Array(data, byteOffset, size / 4)));
    } },
  } as unknown as GPUDevice;
  const instance = { node: new Node('tile') };
  const draw = { instance, modelBuffer: buffer() } as DrawPrimitive;
  const worldOverrides = new Map([[instance, identity()]]);
  const scene = { worldOverrides } as unknown as ActiveScene;
  const prepared = new Map<DrawPrimitive, boolean>();

  assert.equal(prepareDrawModel(device, scene, draw, [5, 0, 0], prepared), false);
  assert.equal(prepareDrawModel(device, scene, draw, [5, 0, 0], prepared), false);
  assert.equal(models.length, 1);
  assert.equal(models[0]![12], 5);
  assert.equal(models[0]![32], 1);

  const mirrored = identity();
  mirrored[0] = -1;
  worldOverrides.set(instance, mirrored);
  assert.equal(prepareDrawModel(device, scene, draw, [-2, 0, 0], new Map()), true);
  assert.equal(models.length, 2);
  assert.equal(models[1]![12], -2);
  assert.equal(models[1]![32], -1);
});
