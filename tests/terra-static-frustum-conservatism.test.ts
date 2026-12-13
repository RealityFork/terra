import assert from 'node:assert/strict';
import test from 'node:test';

const f = Math.fround;
const inside = ([x,y,z,w]:readonly number[]) => -w! <= x! && x! <= w! &&
  -w! <= y! && y! <= w! && 0 <= z! && z! <= w!;
const area2 = (a:readonly number[],b:readonly number[],c:readonly number[]) =>
  (b[0]! - a[0]!) * (c[1]! - a[1]!) - (b[1]! - a[1]!) * (c[0]! - a[0]!);

test('double matrix composition rejects a triangle admitted by an allowed f32 evaluation', () => {
  const translation = 2 ** 25;
  const vertices = [[1.5,-0.5,0.25],[1.5,0.5,0.25],[1.5,0,0.75]] as const;
  // Model x += 2^25; VP x = world.x - 2^25 + .25*y + .25*z.
  // This legal reassociation avoids intermediate overflow and uses f32 results.
  const gpu = vertices.map(([x,y,z]) => {
    const worldX = f(f(x) + translation);
    const clipX = f(f(f(worldX - translation) + f(.25 * y)) + f(.25 * z));
    return [clipX,f(y),f(z),1] as const;
  });
  const ideal = vertices.map(([x,y,z]) => [x + .25*y + .25*z,y,z,1] as const);
  assert.ok(ideal.every(([x,,,w]) => x > w), 'naive double evaluation rejects at right plane');
  assert.ok(gpu.every(inside), 'a permitted f32 evaluation puts every vertex inside');
  assert.notEqual(area2(gpu[0]!,gpu[1]!,gpu[2]!),0,'the simulated f32 triangle is nondegenerate in screen space');
});

test('near-plane and input subnormals can flush to zero', () => {
  const tiny = 2 ** -149;
  assert.equal(f(-tiny),-tiny,'the source is a representable negative f32');
  const ideal = [0,0,-tiny,1] as const;
  const flushed = [0,0,0,1] as const;
  assert.equal(inside(ideal),false);
  assert.equal(inside(flushed),true,'the permitted flushed result lies on the near plane');
});

test('finite double operations can overflow f32 and cannot justify rejection', () => {
  const maxF32 = 3.4028234663852886e38;
  assert.ok(Number.isFinite(maxF32 * 2));
  assert.equal(f(maxF32 * 2),Infinity);
});

test('negative scale requires reordering transformed extrema', () => {
  const transformedMin = -2 * 1, transformedMax = -2 * 3;
  assert.ok(transformedMin > transformedMax);
  assert.deepEqual([Math.min(transformedMin,transformedMax),Math.max(transformedMin,transformedMax)],[-6,-2]);
});
