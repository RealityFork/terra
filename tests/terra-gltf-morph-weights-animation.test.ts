import assert from 'node:assert/strict';
import test from 'node:test';
import {
  GltfMorphWeightsAnimationError,
  prepareGltfMorphWeightsChannel,
} from '../src/terra/gltf/animation/gltf-morph-weights-animation.ts';

function makeDocument(options: {
  readonly times?: readonly number[];
  readonly outputs?: readonly number[];
  readonly targetCount?: number;
  readonly interpolation?: string;
  readonly inputType?: string;
  readonly outputType?: string;
  readonly duplicateChannel?: boolean;
  readonly targetNode?: number;
  readonly min?: number;
  readonly max?: number;
  readonly outputComponentType?: 5120 | 5121 | 5122 | 5123;
  readonly outputNormalized?: boolean;
} = {}) {
  const times = options.times ?? [0, 2];
  const targetCount = options.targetCount ?? 2;
  const outputs = options.outputs ?? [0, -1, 2, 1];
  const inputBytes = new Uint8Array(new Float32Array(times).buffer);
  const outputComponentType = options.outputComponentType ?? 5126;
  const outputBytesPerComponent = outputComponentType === 5122 || outputComponentType === 5123 ? 2
    : outputComponentType === 5126 ? 4 : 1;
  const outputBytes = new Uint8Array(outputs.length * outputBytesPerComponent);
  const outputView = new DataView(outputBytes.buffer);
  outputs.forEach((value, index) => {
    const offset = index * outputBytesPerComponent;
    if (outputComponentType === 5126) outputView.setFloat32(offset, value, true);
    else if (outputComponentType === 5120) outputView.setInt8(offset, value);
    else if (outputComponentType === 5121) outputView.setUint8(offset, value);
    else if (outputComponentType === 5122) outputView.setInt16(offset, value, true);
    else outputView.setUint16(offset, value, true);
  });
  const binary = new Uint8Array(inputBytes.length + outputBytes.length);
  binary.set(inputBytes);
  binary.set(outputBytes, inputBytes.length);
  const bufferViews = [
    { buffer: 0, byteOffset: 0, byteLength: inputBytes.length },
    { buffer: 0, byteOffset: inputBytes.length, byteLength: outputBytes.length },
  ];
  const inputComponents = options.inputType === 'VEC2' ? 2 : 1;
  const outputComponents = options.outputType === 'VEC2' ? 2 : 1;
  const document = {
    buffers: [{ byteLength: binary.byteLength }],
    bufferViews,
    accessors: [
      {
        bufferView: 0, componentType: 5126, count: times.length / inputComponents,
        type: options.inputType ?? 'SCALAR',
        min: [options.min ?? Math.min(...times)], max: [options.max ?? Math.max(...times)],
      },
      {
        bufferView: 1,
        componentType: outputComponentType,
        normalized: outputComponentType === 5126 ? false : options.outputNormalized ?? true,
        count: outputs.length / outputComponents,
        type: options.outputType ?? 'SCALAR',
      },
    ],
    meshes: [{ primitives: [{ targets: Array.from({ length: targetCount }, () => ({})) }] }],
    nodes: [{ mesh: 0 }],
    animations: [{
      samplers: [{ input: 0, output: 1, interpolation: options.interpolation }],
      channels: [{
        sampler: 0,
        target: { node: options.targetNode ?? 0, path: 'weights' },
      }, ...(options.duplicateChannel ? [{
        sampler: 0, target: { node: options.targetNode ?? 0, path: 'weights' },
      }] : [])],
    }],
  };
  return { document, binary };
}

function prepare(options: Parameters<typeof makeDocument>[0] = {}) {
  const fixture = makeDocument(options);
  return {
    fixture,
    sampler: prepareGltfMorphWeightsChannel(fixture.document, [fixture.binary], {
      animationIndex: 0,
      nodeIndex: 0,
      meshIndex: 0,
    }),
  };
}

test('STEP returns the prior key until the next key boundary and clamps at both ends', () => {
  const { sampler } = prepare({
    times: [0, 1, 2],
    outputs: [0, 2, 1, -1, 3, -3],
    interpolation: 'STEP',
  });
  assert.deepEqual([...sampler.sample(-1)], [0, 2]);
  assert.deepEqual([...sampler.sample(0.999)], [0, 2]);
  assert.deepEqual([...sampler.sample(1)], [1, -1]);
  assert.deepEqual([...sampler.sample(3)], [3, -3]);
  assert.equal(sampler.duration, 2);
});

test('LINEAR interpolates both target weights, including negative values', () => {
  const { sampler } = prepare({
    times: [0, 2],
    outputs: [0, -1, 2, 1],
    interpolation: 'LINEAR',
  });
  assert.deepEqual([...sampler.sample(0)], [0, -1]);
  assert.deepEqual([...sampler.sample(1)], [1, 0]);
  assert.deepEqual([...sampler.sample(4)], [2, 1]);
});

test('CUBICSPLINE follows in/value/out triples for each target tuple', () => {
  // Per key: in tangent (2 weights), value (2), out tangent (2).
  const outputs = [
    0, 0, 0, 1, 0, 0,
    0, 0, 2, -1, 0, 0,
  ];
  const { sampler } = prepare({ times: [0, 2], outputs, interpolation: 'CUBICSPLINE' });
  assert.deepEqual([...sampler.sample(0)], [0, 1]);
  assert.deepEqual([...sampler.sample(2)], [2, -1]);
  assert.deepEqual([...sampler.sample(1)], [1, 0]);
});

test('decodes normalized integer morph weights for STEP, LINEAR and CUBICSPLINE', () => {
  const signedByte = prepare({
    times: [0, 1],
    outputs: [-128, 127, 0, -127],
    interpolation: 'STEP',
    outputComponentType: 5120,
  }).sampler;
  assert.deepEqual([...signedByte.sample(0.5)], [-1, 1]);
  assert.deepEqual([...signedByte.sample(1)], [0, -1]);

  const signedShort = prepare({
    times: [0, 2],
    outputs: [-32768, 32767, 0, -32767],
    outputComponentType: 5122,
  }).sampler;
  assert.deepEqual([...signedShort.sample(0)], [-1, 1]);
  assert.deepEqual([...signedShort.sample(2)], [0, -1]);

  const unsignedByte = prepare({
    times: [0, 2],
    outputs: [0, 255, 128, 64],
    outputComponentType: 5121,
  }).sampler;
  const byteMid = unsignedByte.sample(1);
  assert.ok(Math.abs(byteMid[0]! - 64 / 255) < 1e-7);
  assert.ok(Math.abs(byteMid[1]! - 319 / 510) < 1e-7);

  const unsignedShort = prepare({
    times: [0, 2],
    outputs: [0, 65535, 32768, 16384],
    outputComponentType: 5123,
    interpolation: 'LINEAR',
  }).sampler;
  assert.deepEqual([...unsignedShort.sample(0)], [0, 1]);
  const shortEnd = unsignedShort.sample(2);
  assert.ok(Math.abs(shortEnd[0]! - 32768 / 65535) < 1e-7);
  assert.ok(Math.abs(shortEnd[1]! - 16384 / 65535) < 1e-7);

  const cubic = prepare({
    times: [0, 2],
    outputs: [0, 0, 0, 0, 16384, 0, 0, 0, 32767, -32768, 0, 0],
    interpolation: 'CUBICSPLINE',
    outputComponentType: 5122,
  }).sampler;
  const cubicMid = cubic.sample(1);
  assert.ok(Math.abs(cubicMid[0]! - 0.6250038) < 2e-6);
  assert.ok(Math.abs(cubicMid[1]! - -0.5) < 2e-6);
});

test('ignores no-node channels while selecting the requested node weights channel', () => {
  const mixed = makeDocument();
  const channels = mixed.document.animations[0]!.channels as Array<Record<string, unknown>>;
  channels.push({ sampler: 0, target: { path: 'weights' } });
  const selected = prepareGltfMorphWeightsChannel(mixed.document, [mixed.binary], {
    animationIndex: 0,
    nodeIndex: 0,
    meshIndex: 0,
  });
  assert.deepEqual([...selected.sample(1)], [1, 0]);

  const onlyNoNode = makeDocument();
  const onlyChannel = onlyNoNode.document.animations[0]!.channels[0]!;
  delete (onlyChannel.target as Record<string, unknown>).node;
  assert.throws(
    () => prepareGltfMorphWeightsChannel(onlyNoNode.document, [onlyNoNode.binary], {
      animationIndex: 0,
      nodeIndex: 0,
      meshIndex: 0,
    }),
    /has no weights channel for node 0/,
  );

  const malformed = makeDocument();
  const malformedTarget = malformed.document.animations[0]!.channels[0]!.target as Record<string, unknown>;
  delete malformedTarget.node;
  malformedTarget.path = 'unknown';
  assert.throws(
    () => prepareGltfMorphWeightsChannel(malformed.document, [malformed.binary], {
      animationIndex: 0,
      nodeIndex: 0,
      meshIndex: 0,
    }),
    /unsupported target path unknown/,
  );
  malformedTarget.path = 'weights';
  malformedTarget.node = null;
  assert.throws(
    () => prepareGltfMorphWeightsChannel(malformed.document, [malformed.binary], {
      animationIndex: 0,
      nodeIndex: 0,
      meshIndex: 0,
    }),
    /target node must be a non-negative safe integer index/,
  );

  const extension = makeDocument();
  const extensionTarget = extension.document.animations[0]!.channels[0]!.target as Record<string, unknown>;
  delete extensionTarget.node;
  extensionTarget.extensions = { EXT_unknown: {} };
  assert.throws(
    () => prepareGltfMorphWeightsChannel(extension.document, [extension.binary], {
      animationIndex: 0,
      nodeIndex: 0,
      meshIndex: 0,
    }),
    /target extensions are not supported/,
  );
});

test('rejects output accessor counts that do not cover every key and morph target', () => {
  assert.throws(() => prepare({
    times: [0, 1],
    outputs: [0, 1, 2],
    targetCount: 2,
  }), /output accessor count must be 4/);
  assert.throws(() => prepare({
    times: [0, 1],
    outputs: [0, 0, 1, 1, 2, 2],
    targetCount: 2,
    interpolation: 'CUBICSPLINE',
  }), /output accessor count must be 12/);
});

test('rejects invalid accessor layouts, interpolation, times and bounds', () => {
  assert.throws(() => prepare({ inputType: 'VEC2' }), /input must be a non-normalized FLOAT SCALAR/);
  assert.throws(() => prepare({ outputType: 'VEC2' }), /animation output must be a SCALAR accessor/);
  assert.throws(() => prepare({ outputComponentType: 5120, outputNormalized: false }), /must be FLOAT or normalized BYTE/);
  assert.throws(() => prepare({ interpolation: 'UNKNOWN' }), /unsupported interpolation/);
  assert.throws(() => prepare({ times: [0, 0], outputs: [0, 0, 1, 1] }), /strictly increasing/);
  assert.throws(() => prepare({ min: -1 }), /min\/max do not match/);
});

test('rejects cubic samples that overflow Float32 despite finite glTF inputs', () => {
  const { sampler } = prepare({
    times: [0, 3e38],
    targetCount: 1,
    outputs: [0, 0, 3e38, 0, 0, 0],
    interpolation: 'CUBICSPLINE',
  });
  assert.throws(() => sampler.sample(1.5e38), /sampled component 0 exceeds the finite FLOAT range/);
});

test('rejects missing or conflicting selected node channels and a mismatched node mesh', () => {
  const otherTarget = makeDocument({ targetNode: 4 });
  assert.throws(
    () => prepareGltfMorphWeightsChannel(otherTarget.document, [otherTarget.binary], { animationIndex: 0, nodeIndex: 0, meshIndex: 0 }),
    /no weights channel for node 0/,
  );
  const duplicated = makeDocument({ duplicateChannel: true });
  assert.throws(
    () => prepareGltfMorphWeightsChannel(duplicated.document, [duplicated.binary], { animationIndex: 0, nodeIndex: 0, meshIndex: 0 }),
    /multiple conflicting weights channels/,
  );
  const mismatch = makeDocument();
  mismatch.document.nodes[0]!.mesh = 1;
  assert.throws(
    () => prepareGltfMorphWeightsChannel(mismatch.document, [mismatch.binary], { animationIndex: 0, nodeIndex: 0, meshIndex: 0 }),
    /does not reference selected mesh/,
  );
});
