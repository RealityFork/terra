import assert from 'node:assert/strict';
import test from 'node:test';
import { mat4, type mat4 as Mat4 } from '../src/math.ts';
import { GltfAnimationError, prepareGltfAnimation } from '../src/terra/gltf/animation/gltf-animation.ts';
import { Node } from '../src/terra/scene/scene-graph.ts';

interface TestSampler {
  input: number[];
  output: number[];
  path: 'translation' | 'rotation' | 'scale' | 'weights';
  target: number;
  interpolation?: 'STEP' | 'LINEAR' | 'CUBICSPLINE' | string;
}
interface TestDocumentOptions {
  samplers: TestSampler[];
  nodes?: unknown[];
  skins?: unknown[];
  extensionsRequired?: string[];
}

function makeFixture(options: TestDocumentOptions) {
  const chunks: Uint8Array[] = [];
  const accessors: Record<string, unknown>[] = [];
  const bufferViews: Record<string, unknown>[] = [];
  const samplers: Record<string, unknown>[] = [];
  let byteOffset = 0;

  const addAccessor = (values: number[], type: 'SCALAR' | 'VEC3' | 'VEC4') => {
    const bytes = new Uint8Array(values.length * 4);
    const view = new DataView(bytes.buffer);
    values.forEach((value, index) => view.setFloat32(index * 4, value, true));
    const bufferView = bufferViews.length;
    const accessor = accessors.length;
    chunks.push(bytes);
    bufferViews.push({ buffer: 0, byteOffset, byteLength: bytes.length });
    const components = type === 'SCALAR' ? 1 : type === 'VEC3' ? 3 : 4;
    accessors.push({
      bufferView, componentType: 5126, count: values.length / components, type,
      ...(type === 'SCALAR' ? { min: [Math.fround(Math.min(...values))], max: [Math.fround(Math.max(...values))] } : {}),
    });
    byteOffset += bytes.length;
    return accessor;
  };

  for (const sampler of options.samplers) {
    samplers.push({
      input: addAccessor(sampler.input, 'SCALAR'),
      output: addAccessor(sampler.output, sampler.path === 'rotation' ? 'VEC4' : 'VEC3'),
      ...(sampler.interpolation === undefined ? {} : { interpolation: sampler.interpolation }),
    });
  }
  const binary = new Uint8Array(byteOffset);
  let at = 0;
  for (const chunk of chunks) {
    binary.set(chunk, at);
    at += chunk.length;
  }
  const channels = options.samplers.map((sampler, samplerIndex) => ({
    sampler: samplerIndex,
    target: { node: sampler.target, path: sampler.path },
  }));
  return {
    gltf: {
      asset: { version: '2.0' },
      buffers: [{ byteLength: binary.length }],
      bufferViews,
      accessors,
      nodes: options.nodes ?? [{}, {}],
      ...(options.skins === undefined ? {} : { skins: options.skins }),
      ...(options.extensionsRequired === undefined ? {} : { extensionsRequired: options.extensionsRequired }),
      animations: [{ samplers, channels }],
    },
    buffers: [binary],
  };
}

function closeMatrix(actual: ArrayLike<number>, expected: ArrayLike<number>, epsilon = 1e-5): void {
  assert.equal(actual.length, 16);
  for (let index = 0; index < 16; index += 1) {
    assert.ok(Math.abs(actual[index]! - expected[index]!) <= epsilon,
      `matrix component ${index}: expected ${expected[index]}, got ${actual[index]}`);
  }
}
function translated(x: number, y: number, z: number): Mat4 {
  const result = mat4.create();
  result[12] = x;
  result[13] = y;
  result[14] = z;
  return result;
}
function nodeMap(...nodes: Node[]): Map<number, Node> {
  return new Map(nodes.map((node, index) => [index, node]));
}

type RotationComponentType = 5120 | 5121 | 5122 | 5123;

function makeRotationFormatFixture(
  componentType: RotationComponentType,
  normalized: boolean,
  interpolation: 'STEP' | 'LINEAR' | 'CUBICSPLINE' = 'LINEAR',
) {
  const input = new Uint8Array(8);
  const inputView = new DataView(input.buffer);
  inputView.setFloat32(0, 0, true);
  inputView.setFloat32(4, 1, true);
  const cubic = interpolation === 'CUBICSPLINE';
  const secondRotation = cubic
    ? [0, 0, Math.SQRT1_2, Math.SQRT1_2]
    : [0, 0, 1, 0];
  const values = cubic
    ? [0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0,
      0, 0, 0, 0, ...secondRotation, 0, 0, 0, 0]
    : [0, 0, 0, 1, ...secondRotation];
  const bytesPerComponent = componentType === 5122 || componentType === 5123 ? 2 : 1;
  const output = new Uint8Array(values.length * bytesPerComponent);
  const outputView = new DataView(output.buffer);
  const max = componentType === 5120 ? 127 : componentType === 5122 ? 32767 :
    componentType === 5121 ? 255 : 65535;
  values.forEach((value, index) => {
    const encoded = normalized ? Math.round(value * max) : value;
    const offset = index * bytesPerComponent;
    switch (componentType) {
      case 5120: outputView.setInt8(offset, encoded); break;
      case 5121: outputView.setUint8(offset, encoded); break;
      case 5122: outputView.setInt16(offset, encoded, true); break;
      case 5123: outputView.setUint16(offset, encoded, true); break;
    }
  });
  const binary = new Uint8Array(input.length + output.length);
  binary.set(input, 0);
  binary.set(output, input.length);
  return {
    gltf: {
      asset: { version: '2.0' },
      buffers: [{ byteLength: binary.length }],
      bufferViews: [
        { buffer: 0, byteOffset: 0, byteLength: input.length },
        { buffer: 0, byteOffset: input.length, byteLength: output.length },
      ],
      accessors: [
        { bufferView: 0, componentType: 5126, count: 2, type: 'SCALAR', min: [0], max: [1] },
        { bufferView: 1, componentType, normalized, count: values.length / 4, type: 'VEC4' },
      ],
      nodes: [{}],
      animations: [{
        samplers: [{ input: 0, output: 1, interpolation }],
        channels: [{ sampler: 0, target: { node: 0, path: 'rotation' } }],
      }],
    },
    buffers: [binary],
  };
}

test('decodes normalized integer rotation outputs for each glTF component type and interpolation', () => {
  const expectedHalfTurn = new Float32Array([
    0, 1, 0, 0,
    -1, 0, 0, 0,
    0, 0, 1, 0,
    0, 0, 0, 1,
  ]);
  for (const componentType of [5120, 5121, 5122, 5123] as const) {
    const fixture = makeRotationFormatFixture(componentType, true);
    const node = new Node(`rotation-${componentType}`);
    prepareGltfAnimation(fixture.gltf, fixture.buffers, nodeMap(node)).update(0.5);
    closeMatrix(node.localMatrix, expectedHalfTurn, componentType < 5122 ? 0.025 : 0.0002);
  }

  const step = makeRotationFormatFixture(5121, true, 'STEP');
  const stepNode = new Node('step-normalized-rotation');
  prepareGltfAnimation(step.gltf, step.buffers, nodeMap(stepNode)).update(0.5);
  closeMatrix(stepNode.localMatrix, mat4.create());

  const cubic = makeRotationFormatFixture(5123, true, 'CUBICSPLINE');
  const cubicNode = new Node('cubic-normalized-rotation');
  prepareGltfAnimation(cubic.gltf, cubic.buffers, nodeMap(cubicNode)).update(0.5);
  const quarterTurn = Math.PI / 4;
  const expectedQuarterTurn = new Float32Array([
    Math.cos(quarterTurn), Math.sin(quarterTurn), 0, 0,
    -Math.sin(quarterTurn), Math.cos(quarterTurn), 0, 0,
    0, 0, 1, 0,
    0, 0, 0, 1,
  ]);
  closeMatrix(cubicNode.localMatrix, expectedQuarterTurn, 0.0002);
});

test('continues to reject non-normalized integer rotation outputs', () => {
  const fixture = makeRotationFormatFixture(5120, false, 'LINEAR');
  assert.throws(
    () => prepareGltfAnimation(fixture.gltf, fixture.buffers, nodeMap(new Node())),
    /output for rotation must be FLOAT or normalized integer VEC4/,
  );
});

test('decodes indexed channels and applies translation and rotation to two nodes', () => {
  const fixture = makeFixture({
    nodes: [
      { translation: [1, 2, 3], scale: [2, 2, 2] },
      { translation: [0, 5, 0] },
    ],
    samplers: [
      { target: 0, path: 'translation', input: [0, 2], output: [1, 2, 3, 5, 2, 3] },
      { target: 0, path: 'rotation', input: [0, 2], output: [0, 0, 0, 1, 0, 0, 1, 0] },
      { target: 1, path: 'translation', input: [0, 2], output: [0, 5, 0, 0, 9, 0] },
    ],
  });
  const first = new Node('first');
  const second = new Node('second');
  const clip = prepareGltfAnimation(fixture.gltf, fixture.buffers, nodeMap(first, second));

  assert.equal(clip.animationIndex, 0);
  assert.equal(clip.duration, 2);
  clip.update(1);
  closeMatrix(first.localMatrix, new Float32Array([
    0, 2, 0, 0,
    -2, 0, 0, 0,
    0, 0, 2, 0,
    3, 2, 3, 1,
  ]));
  closeMatrix(second.localMatrix, translated(0, 7, 0));
  clip.update(9);
  closeMatrix(second.localMatrix, translated(0, 9, 0));
  clip.update(5, { loop: true });
  closeMatrix(second.localMatrix, translated(0, 7, 0));
  clip.reset();
  closeMatrix(first.localMatrix, new Float32Array([
    2, 0, 0, 0,
    0, 2, 0, 0,
    0, 0, 2, 0,
    1, 2, 3, 1,
  ]));
  closeMatrix(second.localMatrix, translated(0, 5, 0));
});

test('rejects byteStride on either animation input or output accessor bufferView', () => {
  const inputStride = makeFixture({
    samplers: [{ target: 0, path: 'translation', input: [0, 1], output: [0, 0, 0, 1, 0, 0] }],
  });
  (inputStride.gltf.bufferViews[0] as Record<string, unknown>).byteStride = 4;
  assert.throws(
    () => prepareGltfAnimation(inputStride.gltf, inputStride.buffers, nodeMap(new Node())),
    /sampler 0 input accessor bufferView must not define byteStride/,
  );

  const outputStride = makeFixture({
    samplers: [{ target: 0, path: 'translation', input: [0, 1], output: [0, 0, 0, 1, 0, 0] }],
  });
  (outputStride.gltf.bufferViews[1] as Record<string, unknown>).byteStride = 12;
  assert.throws(
    () => prepareGltfAnimation(outputStride.gltf, outputStride.buffers, nodeMap(new Node())),
    /sampler 0 output accessor bufferView must not define byteStride/,
  );
});

test('supports STEP and CUBICSPLINE prepared from accessor counts', () => {
  const step = makeFixture({
    samplers: [{
      target: 0, path: 'translation', interpolation: 'STEP', input: [0, 1],
      output: [0, 0, 0, 10, 0, 0],
    }],
  });
  const node = new Node('step');
  prepareGltfAnimation(step.gltf, step.buffers, nodeMap(node)).update(0.75);
  closeMatrix(node.localMatrix, translated(0, 0, 0));

  const cubic = makeFixture({
    samplers: [{
      target: 0, path: 'translation', interpolation: 'CUBICSPLINE', input: [0, 2],
      // key0: in,value,out; key1: in,value,out
      output: [0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0],
    }],
  });
  const cubicNode = new Node('cubic');
  prepareGltfAnimation(cubic.gltf, cubic.buffers, nodeMap(cubicNode)).update(1);
  closeMatrix(cubicNode.localMatrix, translated(1.25, 0, 0));
});

test('validates animation selection, channel sampler and node indices', () => {
  const fixture = makeFixture({
    samplers: [{ target: 0, path: 'translation', input: [0], output: [1, 2, 3] }],
  });
  const mappedNode = new Node('mapped');
  const nodes = nodeMap(mappedNode);
  const structuralReadonlyMap = { get: (key: number) => key === 0 ? mappedNode : undefined } as unknown as ReadonlyMap<number, Node>;
  assert.equal(prepareGltfAnimation(fixture.gltf, fixture.buffers, structuralReadonlyMap).duration, 0);
  assert.throws(() => prepareGltfAnimation(fixture.gltf, fixture.buffers, nodes, 3), /missing animation 3/);

  const badSampler = structuredClone(fixture.gltf) as Record<string, any>;
  badSampler.animations[0].channels[0].sampler = 7;
  assert.throws(() => prepareGltfAnimation(badSampler, fixture.buffers, nodes), /missing sampler 7/);

  const badTarget = structuredClone(fixture.gltf) as Record<string, any>;
  badTarget.animations[0].channels[0].target.node = 9;
  assert.throws(() => prepareGltfAnimation(badTarget, fixture.buffers, nodes), /missing node 9/);

  assert.throws(() => prepareGltfAnimation(fixture.gltf, fixture.buffers, new Map()), /no Node for glTF node 0/);
});

test('ignores channels without target nodes and returns a no-op clip when none remain', () => {
  const mixed = makeFixture({
    nodes: [{}, {}],
    samplers: [
      { target: 0, path: 'translation', input: [0, 2], output: [0, 0, 0, 4, 0, 0] },
      { target: 1, path: 'scale', input: [0, 5], output: [1, 1, 1, 3, 3, 3] },
    ],
  });
  const channels = mixed.gltf.animations[0]!.channels as Array<{ target: Record<string, unknown> }>;
  delete channels[1]!.target.node;
  const animated = new Node('animated');
  const ignored = new Node('ignored');
  const ignoredBefore = ignored.localMatrix.slice();
  const mixedClip = prepareGltfAnimation(mixed.gltf, mixed.buffers, nodeMap(animated, ignored));
  assert.equal(mixedClip.duration, 2);
  mixedClip.update(1);
  closeMatrix(animated.localMatrix, translated(2, 0, 0));
  closeMatrix(ignored.localMatrix, ignoredBefore);

  const onlyIgnored = makeFixture({
    samplers: [{ target: 0, path: 'translation', input: [0, 3], output: [1, 2, 3, 4, 5, 6] }],
  });
  const onlyChannels = onlyIgnored.gltf.animations[0]!.channels as Array<{ target: Record<string, unknown> }>;
  delete onlyChannels[0]!.target.node;
  const untouched = new Node('untouched');
  const before = untouched.localMatrix.slice();
  const emptyClip = prepareGltfAnimation(onlyIgnored.gltf, onlyIgnored.buffers, nodeMap(untouched));
  assert.equal(emptyClip.duration, 0);
  assert.equal(emptyClip.animationIndex, 0);
  assert.equal(emptyClip.update(100, { loop: true }), emptyClip);
  assert.equal(emptyClip.reset(), emptyClip);
  closeMatrix(untouched.localMatrix, before);

  const malformedTarget = structuredClone(onlyIgnored.gltf) as Record<string, any>;
  malformedTarget.animations[0].channels[0].target.path = 'unknown';
  assert.throws(
    () => prepareGltfAnimation(malformedTarget, onlyIgnored.buffers, nodeMap(untouched)),
    /unsupported target path unknown/,
  );
  malformedTarget.animations[0].channels[0].target.path = 'translation';
  malformedTarget.animations[0].channels[0].target.node = null;
  assert.throws(
    () => prepareGltfAnimation(malformedTarget, onlyIgnored.buffers, nodeMap(untouched)),
    /target node must be a non-negative safe integer/,
  );
  delete malformedTarget.animations[0].channels[0].target.node;
  malformedTarget.extensionsRequired = ['EXT_unknown_required'];
  assert.throws(
    () => prepareGltfAnimation(malformedTarget, onlyIgnored.buffers, nodeMap(untouched)),
    /required glTF extensions are not supported/,
  );
});

test('rejects weights, skin channels, required extensions, invalid interpolation and malformed accessors', () => {
  const weights = makeFixture({
    samplers: [{ target: 0, path: 'weights', input: [0], output: [1, 2, 3] }],
  });
  assert.throws(() => prepareGltfAnimation(weights.gltf, weights.buffers, nodeMap(new Node())), /weights animation/);

  const skinned = makeFixture({
    nodes: [{ skin: 0 }],
    skins: [{ joints: [0] }],
    samplers: [{ target: 0, path: 'translation', input: [0], output: [1, 2, 3] }],
  });
  assert.throws(() => prepareGltfAnimation(skinned.gltf, skinned.buffers, nodeMap(new Node())), /skin node/);

  const extension = makeFixture({
    extensionsRequired: ['KHR_some_extension'],
    samplers: [{ target: 0, path: 'translation', input: [0], output: [1, 2, 3] }],
  });
  assert.throws(() => prepareGltfAnimation(extension.gltf, extension.buffers, nodeMap(new Node())), /required glTF extensions/);

  const invalidInterpolation = makeFixture({
    samplers: [{ target: 0, path: 'translation', interpolation: 'BEZIER', input: [0], output: [1, 2, 3] }],
  });
  assert.throws(() => prepareGltfAnimation(invalidInterpolation.gltf, invalidInterpolation.buffers, nodeMap(new Node())), /unsupported interpolation/);

  const malformed = structuredClone(extension.gltf) as Record<string, any>;
  delete malformed.extensionsRequired;
  malformed.accessors[1].type = 'VEC4';
  assert.throws(() => prepareGltfAnimation(malformed, extension.buffers, nodeMap(new Node())), /data exceeds bufferView bounds|output for translation must be/);
});

test('rejects malformed extensionsRequired declarations before animation decoding', () => {
  const fixture = makeFixture({ samplers: [{ target: 0, path: 'translation', input: [0], output: [1, 2, 3] }] });
  const empty = structuredClone(fixture.gltf) as Record<string, unknown>;
  empty.extensionsRequired = [];
  assert.throws(
    () => prepareGltfAnimation(empty, fixture.buffers, nodeMap(new Node())),
    /extensionsRequired must contain at least one extension/,
  );
  const invalidEntry = structuredClone(fixture.gltf) as Record<string, unknown>;
  invalidEntry.extensionsRequired = [''];
  assert.throws(
    () => prepareGltfAnimation(invalidEntry, fixture.buffers, nodeMap(new Node())),
    /extensionsRequired\[0\] must be a non-empty string/,
  );
});

test('requires matching scalar input min/max with FLOAT rounding', () => {
  const fixture = makeFixture({
    samplers: [{ target: 0, path: 'translation', input: [0.1, 0.2], output: [0, 0, 0, 1, 0, 0] }],
  });
  const missing = structuredClone(fixture.gltf) as Record<string, any>;
  delete missing.accessors[0].min;
  assert.throws(
    () => prepareGltfAnimation(missing, fixture.buffers, nodeMap(new Node())),
    /requires scalar min and max/,
  );

  const mismatched = structuredClone(fixture.gltf) as Record<string, any>;
  mismatched.accessors[0].min = [0.15];
  assert.throws(
    () => prepareGltfAnimation(mismatched, fixture.buffers, nodeMap(new Node())),
    /min\/max do not match decoded FLOAT values/,
  );
  assert.equal(prepareGltfAnimation(fixture.gltf, fixture.buffers, nodeMap(new Node())).duration, Math.fround(0.2));
});

test('rejects matrix nodes, duplicate property channels and invalid playback inputs', () => {
  const matrix = makeFixture({
    nodes: [{ matrix: Array.from(mat4.create()) }],
    samplers: [{ target: 0, path: 'translation', input: [0], output: [1, 2, 3] }],
  });
  assert.throws(() => prepareGltfAnimation(matrix.gltf, matrix.buffers, nodeMap(new Node())), /must use TRS/);

  const duplicate = makeFixture({
    samplers: [
      { target: 0, path: 'translation', input: [0], output: [1, 2, 3] },
      { target: 0, path: 'translation', input: [0], output: [4, 5, 6] },
    ],
  });
  assert.throws(() => prepareGltfAnimation(duplicate.gltf, duplicate.buffers, nodeMap(new Node())), /conflicting animation channels/);

  const fixture = makeFixture({
    samplers: [{ target: 0, path: 'translation', input: [0], output: [1, 2, 3] }],
  });
  const clip = prepareGltfAnimation(fixture.gltf, fixture.buffers, nodeMap(new Node()));
  assert.throws(() => clip.update(-1), /finite and non-negative/);
  assert.throws(() => clip.update(1, { loop: 'yes' } as never), /loop must be a boolean/);
});
