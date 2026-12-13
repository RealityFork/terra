import assert from 'node:assert/strict';
import { test } from 'node:test';
import { createTerraBox, createTerraPlane, createTerraSphere } from '../src/terra/scene/programmatic-primitives.ts';

test('programmatic primitives have outward triangles, consistent tangent frames and UV0', () => {
  const segments = 12, rings = 6;
  const sphere = createTerraSphere({ radius: 2, segments, rings });
  for (const [mesh, count] of [[createTerraPlane(), 6], [createTerraBox(), 36], [sphere, 6 * segments * (rings - 1)]] as const) {
    const { positions, indices } = mesh;
    const normals = mesh.normals!, uv = mesh.texcoords!, tangents = mesh.tangents!;
    assert.equal(indices.length, count);
    assert.equal(positions.length, normals.length);
    assert.equal(uv.length * 3, positions.length * 2);
    assert.equal(tangents.length * 3, positions.length * 4);
    for (let i = 0; i < indices.length; i += 3) {
      const a = indices[i]! * 3, b = indices[i + 1]! * 3, c = indices[i + 2]! * 3;
      const ux = positions[b]! - positions[a]!, uy = positions[b + 1]! - positions[a + 1]!, uz = positions[b + 2]! - positions[a + 2]!;
      const vx = positions[c]! - positions[a]!, vy = positions[c + 1]! - positions[a + 1]!, vz = positions[c + 2]! - positions[a + 2]!;
      const dot = (uy * vz - uz * vy) * normals[a]! + (uz * vx - ux * vz) * normals[a + 1]! + (ux * vy - uy * vx) * normals[a + 2]!;
      assert.ok(dot > 0, 'triangle is nondegenerate and faces outward');
    }
    for (let i = 0; i < positions.length / 3; i++) {
      const [x, y, z, handedness] = tangents.slice(i * 4, i * 4 + 4);
      const [nx, ny, nz] = normals.slice(i * 3, i * 3 + 3);
      assert.ok(Math.abs(Math.hypot(x!, y!, z!) - 1) < 1e-6);
      assert.ok(Math.abs(x! * nx! + y! * ny! + z! * nz!) < 1e-6);
      assert.equal(Math.abs(handedness!), 1);
    }
  }
  for (let row = 0; row <= rings; row++) {
    const start = row * (segments + 1), end = start + segments;
    assert.deepEqual(sphere.positions.slice(start * 3, start * 3 + 3), sphere.positions.slice(end * 3, end * 3 + 3));
    assert.equal(sphere.texcoords![start * 2], 0);
    assert.equal(sphere.texcoords![end * 2], 1);
  }
});
