import assert from 'node:assert/strict';
import test from 'node:test';
import { GltfSkinError, computeSkinJointMatrices, readGltfSkins } from '../src/terra/gltf/animation/gltf-skinning.ts';
import { Node } from '../src/terra/scene/scene-graph.ts';

function translation(x: number, y = 0, z = 0): Float32Array {
  const m = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, x, y, z, 1]);
  return m;
}

function trsScaleTranslate(sx: number, sy: number, sz: number, tx: number, ty = 0, tz = 0): Float32Array {
  return new Float32Array([sx, 0, 0, 0, 0, sy, 0, 0, 0, 0, sz, 0, tx, ty, tz, 1]);
}

function addMat4Accessor(matrices: readonly ArrayLike<number>[], type = 'MAT4', componentType = 5126) {
  const values = matrices.flatMap((matrix) => Array.from(matrix));
  const bytes = new Uint8Array(values.length * 4);
  const view = new DataView(bytes.buffer);
  values.forEach((value, i) => view.setFloat32(i * 4, value, true));
  return {
    buffers: [{ byteLength: bytes.length }],
    bufferViews: [{ buffer: 0, byteLength: bytes.length }],
    accessors: [{ bufferView: 0, componentType, count: matrices.length, type }],
    binary: bytes,
  };
}

function closeMatrix(actual: ArrayLike<number>, expected: ArrayLike<number>, epsilon = 1e-5) {
  assert.equal(actual.length, expected.length);
  for (let i = 0; i < actual.length; i += 1) {
    assert.ok(Math.abs(actual[i]! - expected[i]!) <= epsilon, `component ${i}: expected ${expected[i]}, got ${actual[i]}`);
  }
}

test('rest pose cancels inverse bind and animated joint uses mesh-local column-major transform', () => {
  const root = new Node('root');
  const mesh = new Node('mesh', trsScaleTranslate(-2, 3, 0.5, 4, -1, 2));
  const joint = new Node('joint', translation(10, 2, 1));
  root.add(mesh);
  root.add(joint);

  // inverse(jointWorld) * meshWorld for the bind pose.
  const inverseBind = trsScaleTranslate(-2, 3, 0.5, -6, -3, 1);
  const accessor = addMat4Accessor([inverseBind]);
  const document = {
    nodes: [{}, { mesh: 0, skin: 0 }, {}],
    skins: [{ joints: [2], inverseBindMatrices: 0 }],
    buffers: accessor.buffers,
    bufferViews: accessor.bufferViews,
    accessors: accessor.accessors,
  };
  const imported = readGltfSkins(document, [accessor.binary], (index) => [root, mesh, joint][index]);

  closeMatrix(computeSkinJointMatrices(imported.skins[0]!, mesh), new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]));
  assert.equal(imported.getSkinForNode(1), imported.skins[0]);

  // Move the joint two world-space units; negative mesh scale maps that to -1 locally.
  joint.setLocalMatrix(translation(12, 2, 1));
  const animated = computeSkinJointMatrices(imported.skins[0]!, mesh);
  const expected = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, -1, 0, 0, 1]);
  closeMatrix(animated, expected);
});

test('supports multiple skins, missing inverse bind identity, and accessor order', () => {
  const root = new Node();
  const meshA = new Node('meshA');
  const jointA = new Node('jointA', translation(3, 0, 0));
  const meshB = new Node('meshB');
  const jointB = new Node('jointB', translation(7, 0, 0));
  root.add(meshA); root.add(jointA); root.add(meshB); root.add(jointB);
  const accessor = addMat4Accessor([translation(-7, 0, 0)]);
  const doc = {
    nodes: [{}, { mesh: 0, skin: 0 }, {}, { mesh: 1, skin: 1 }, {}],
    skins: [{ joints: [2] }, { joints: [4], inverseBindMatrices: 0 }],
    buffers: accessor.buffers, bufferViews: accessor.bufferViews, accessors: accessor.accessors,
  };
  const nodes = [root, meshA, jointA, meshB, jointB];
  const skins = readGltfSkins(doc, [accessor.binary], (index) => nodes[index]);
  assert.deepEqual(Array.from(skins.skins[0]!.inverseBindMatrices[0]!), Array.from(new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1])));
  closeMatrix(computeSkinJointMatrices(skins.skins[0]!, meshA), translation(3, 0, 0));
  closeMatrix(computeSkinJointMatrices(skins.skins[1]!, meshB), new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]));
});

test('validates common joint roots while allowing singleton and joint-as-root skins', () => {
  const root = new Node('scene root');
  const jointRoot = new Node('joint root');
  const childJoint = new Node('child joint');
  const siblingA = new Node('sibling A');
  const siblingB = new Node('sibling B');
  root.add(jointRoot);
  jointRoot.add(childJoint);
  root.add(siblingA);
  root.add(siblingB);

  const nodes = [{}, {}, {}, {}, {}];
  const sourceNodes = [root, jointRoot, childJoint, siblingA, siblingB];
  const resolver = (index: number) => sourceNodes[index];

  assert.equal(readGltfSkins({ nodes: nodes.slice(0, 2), skins: [{ joints: [1] }] }, [], resolver).skins.length, 1);
  assert.equal(readGltfSkins({ nodes: nodes.slice(0, 3), skins: [{ joints: [1, 2] }] }, [], resolver).skins.length, 1);
  assert.equal(readGltfSkins({ nodes, skins: [{ joints: [3, 4] }] }, [], resolver).skins.length, 1);
});

test('rejects joints without a common source node in the supplied scene', () => {
  const left = new Node('left root');
  const right = new Node('right root');
  const disconnected = [{}, {}];
  assert.throws(
    () => readGltfSkins({ nodes: disconnected, skins: [{ joints: [0, 1] }] }, [], (index) => [left, right][index]),
    /common root/,
  );

  const syntheticWrapper = new Node('not a glTF node');
  const jointA = new Node('joint A');
  const jointB = new Node('joint B');
  syntheticWrapper.add(jointA);
  syntheticWrapper.add(jointB);
  assert.throws(
    () => readGltfSkins({ nodes: disconnected, skins: [{ joints: [0, 1] }] }, [], (index) => [jointA, jointB][index]),
    /common root/,
  );
});

test('rejects invalid joint, skin binding, duplicate, unavailable, and skeleton references', () => {
  const nodes = [new Node(), new Node(), new Node()];
  const resolver = (index: number) => nodes[index];
  assert.throws(() => readGltfSkins({ nodes: [{}], skins: [{ joints: [1] }] }, [], resolver), GltfSkinError);
  assert.throws(() => readGltfSkins({ nodes: [{}, {}], skins: [{ joints: [1, 1] }] }, [], resolver), /unique/);
  assert.throws(() => readGltfSkins({ nodes: [{}, {}], skins: [{ joints: [1] }] }, [], () => undefined), /not available/);
  assert.throws(() => readGltfSkins({ nodes: [{}, { mesh: 0, skin: 3 }], skins: [{ joints: [0] }] }, [], resolver), /nodes\[1\]\.skin/);
  assert.throws(() => readGltfSkins({ nodes: [{}, { mesh: 0, skin: 0 }], skins: [{ joints: [1], skeleton: 0 }] }, [], resolver), /ancestor/);
});

test('rejects inverse bind accessor with too few matrices, wrong type, or invalid index', () => {
  const root = new Node(); const j0 = new Node(); const j1 = new Node();
  root.add(j0); root.add(j1);
  const nodes = [{}, {}, {}];
  const resolver = (index: number) => [root, j0, j1][index];
  const short = addMat4Accessor([new Float32Array(16)]);
  const shortDoc = { nodes, skins: [{ joints: [1, 2], inverseBindMatrices: 0 }], buffers: short.buffers, bufferViews: short.bufferViews, accessors: short.accessors };
  assert.throws(() => readGltfSkins(shortDoc, [short.binary], resolver), /at least the joint count/);

  const wrong = addMat4Accessor([new Float32Array(16)], 'VEC4');
  const wrongDoc = { nodes, skins: [{ joints: [1], inverseBindMatrices: 0 }], buffers: wrong.buffers, bufferViews: wrong.bufferViews, accessors: wrong.accessors };
  assert.throws(() => readGltfSkins(wrongDoc, [wrong.binary], resolver), /FLOAT MAT4/);

  assert.throws(() => readGltfSkins({ nodes, skins: [{ joints: [1], inverseBindMatrices: 9 }] }, [], resolver), /Missing accessor/);
});

test('requires affine inverse-bind matrices and accepts valid column-major transforms', () => {
  const root = new Node('root');
  const mesh = new Node('mesh');
  root.add(mesh);
  const nodes = [{}, { mesh: 0, skin: 0 }];
  const resolver = (index: number) => [root, mesh][index];

  const valid = addMat4Accessor([translation(-3, 2, 1)]);
  const validDocument = {
    nodes,
    skins: [{ joints: [1], inverseBindMatrices: 0 }],
    buffers: valid.buffers,
    bufferViews: valid.bufferViews,
    accessors: valid.accessors,
  };
  const imported = readGltfSkins(validDocument, [valid.binary], resolver);
  closeMatrix(imported.skins[0]!.inverseBindMatrices[0]!, translation(-3, 2, 1));

  const projective = translation(-3, 2, 1);
  projective[3] = 0.25;
  const invalid = addMat4Accessor([projective]);
  const invalidDocument = {
    nodes,
    skins: [{ joints: [1], inverseBindMatrices: 0 }],
    buffers: invalid.buffers,
    bufferViews: invalid.bufferViews,
    accessors: invalid.accessors,
  };
  assert.throws(
    () => readGltfSkins(invalidDocument, [invalid.binary], resolver),
    /fourth row must be/,
  );
});

test('rejects strided inverse-bind matrix accessors', () => {
  const root = new Node('root');
  const joint = new Node('joint');
  root.add(joint);
  const accessor = addMat4Accessor([translation(0)]);
  const document = {
    nodes: [{}, {}],
    skins: [{ joints: [1], inverseBindMatrices: 0 }],
    buffers: accessor.buffers,
    bufferViews: [{ ...accessor.bufferViews[0], byteStride: 64 }],
    accessors: accessor.accessors,
  };
  assert.throws(
    () => readGltfSkins(document, [accessor.binary], (index) => [root, joint][index]),
    /inverse bind matrices are tightly packed/,
  );
});

test('accepts sparse inverse-bind matrices without a base bufferView', () => {
  const root = new Node('root');
  const jointA = new Node('joint A');
  const jointB = new Node('joint B');
  root.add(jointA);
  root.add(jointB);
  const identityMatrix = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
  const binary = new Uint8Array(132);
  binary.set([0, 1], 0);
  const view = new DataView(binary.buffer);
  [...identityMatrix, ...identityMatrix].forEach((value, component) => {
    view.setFloat32(4 + component * 4, value, true);
  });
  const document = {
    nodes: [{}, {}, {}],
    skins: [{ joints: [1, 2], inverseBindMatrices: 0 }],
    buffers: [{ byteLength: binary.byteLength }],
    bufferViews: [
      { buffer: 0, byteOffset: 0, byteLength: 2 },
      { buffer: 0, byteOffset: 4, byteLength: 128 },
    ],
    accessors: [{
      componentType: 5126,
      count: 2,
      type: 'MAT4',
      sparse: {
        count: 2,
        indices: { bufferView: 0, componentType: 5121 },
        values: { bufferView: 1 },
      },
    }],
  };
  const imported = readGltfSkins(document, [binary], (index) => [root, jointA, jointB][index]);
  assert.equal(imported.skins[0]!.inverseBindMatrices.length, 2);
  closeMatrix(imported.skins[0]!.inverseBindMatrices[0]!, identityMatrix);
  closeMatrix(imported.skins[0]!.inverseBindMatrices[1]!, identityMatrix);
});

test('singular mesh world matrix is a clear error and never emits NaN', () => {
  const root = new Node();
  const mesh = new Node('mesh', trsScaleTranslate(1, 0, 1, 0));
  const joint = new Node('joint');
  root.add(mesh); root.add(joint);
  const doc = { nodes: [{}, { mesh: 0, skin: 0 }, {}], skins: [{ joints: [2] }] };
  const skins = readGltfSkins(doc, [], (index) => [root, mesh, joint][index]);
  assert.throws(() => computeSkinJointMatrices(skins.skins[0]!, mesh), /singular/);
});
