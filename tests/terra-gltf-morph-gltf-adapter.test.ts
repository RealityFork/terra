import assert from 'node:assert/strict';
import test from 'node:test';
import { morphVertexAttributesCpu } from '../src/terra/gltf/animation/gltf-morph-cpu.ts';
import { prepareGltfGpuMorphPrimitive } from '../src/terra/gltf/animation/gltf-morph-gltf-adapter.ts';

interface AccessorInput {
  readonly values: readonly number[];
  readonly componentType?: number;
  readonly type?: string;
  readonly normalized?: boolean;
}

function makeFixture(inputs: readonly AccessorInput[] = [
  { values: [0, 0, 0, 1, 0, 0] }, // 0 base POSITION
  { values: [0, 0, 1, 0, 0, 1] }, // 1 base NORMAL
  { values: [1, 0, 0, 2, 0, 0] }, // 2 target 0 POSITION
  { values: [0, 1, 0, 0, 1, 0] }, // 3 target 0 NORMAL
  { values: [0, 3, 0, 0, 4, 0] }, // 4 target 1 POSITION
  { values: [0, 0, 0] }, // 5 alternate short target accessor
]) {
  const views: Array<Record<string, unknown>> = [];
  const accessors: Array<Record<string, unknown>> = [];
  const chunks: Uint8Array[] = [];
  let offset = 0;
  for (const input of inputs) {
    const componentType = input.componentType ?? 5126;
    const bytesPerComponent = componentType === 5126 || componentType === 5125 ? 4 : componentType === 5123 || componentType === 5122 ? 2 : 1;
    const bytes = new Uint8Array(input.values.length * bytesPerComponent);
    const view = new DataView(bytes.buffer);
    input.values.forEach((value, i) => {
      const at = i * bytesPerComponent;
      if (componentType === 5126) view.setFloat32(at, value, true);
      else if (componentType === 5125) view.setUint32(at, value, true);
      else if (componentType === 5123) view.setUint16(at, value, true);
      else if (componentType === 5122) view.setInt16(at, value, true);
      else if (componentType === 5121) view.setUint8(at, value);
      else view.setInt8(at, value);
    });
    views.push({ buffer: 0, byteOffset: offset, byteLength: bytes.byteLength });
    const type = input.type ?? 'VEC3';
    const components = type === 'SCALAR' ? 1 : type === 'VEC2' ? 2 : type === 'VEC4' ? 4 : type === 'VEC3' ? 3 : 3;
    const finiteValues = input.values.map(Math.fround).filter(Number.isFinite);
    const vec3Bounds = type === 'VEC3' && finiteValues.length > 0
      ? {
          min: [0, 1, 2].map((axis) => Math.min(...finiteValues.filter((_, i) => i % 3 === axis))),
          max: [0, 1, 2].map((axis) => Math.max(...finiteValues.filter((_, i) => i % 3 === axis))),
        }
      : {};
    accessors.push({
      bufferView: accessors.length,
      componentType,
      count: input.values.length / components,
      type,
      ...vec3Bounds,
      ...(input.normalized ? { normalized: true } : {}),
    });
    chunks.push(bytes);
    offset += bytes.byteLength;
  }
  const binary = new Uint8Array(offset);
  let writeOffset = 0;
  for (const chunk of chunks) {
    binary.set(chunk, writeOffset);
    writeOffset += chunk.byteLength;
  }
  return {
    binary,
    document: {
      buffers: [{ byteLength: binary.byteLength }],
      bufferViews: views,
      accessors,
      meshes: [{
        weights: [0.25, 0.5],
        primitives: [{
          attributes: { POSITION: 0, NORMAL: 1 },
          targets: [{ POSITION: 2, NORMAL: 3 }, { POSITION: 4 }],
        }],
      }],
      nodes: [{ mesh: 0, weights: [-1, 0.2] }, { mesh: 0 }],
    } as Record<string, any>,
  };
}

test('prepares dense target arrays and node weights override mesh defaults', () => {
  const fixture = makeFixture();
  const prepared = prepareGltfGpuMorphPrimitive(fixture.document, [fixture.binary], {
    meshIndex: 0,
    primitiveIndex: 0,
    nodeIndex: 0,
  });
  assert.equal(prepared.vertexCount, 2);
  assert.equal(prepared.targetCount, 2);
  assert.deepEqual([...prepared.initialWeights], [-1, Math.fround(0.2)]);
  assert.deepEqual([...prepared.source.targets[0]!.positionDeltas!], [1, 0, 0, 2, 0, 0]);
  assert.deepEqual([...prepared.source.targets[0]!.normalDeltas!], [0, 1, 0, 0, 1, 0]);
  assert.deepEqual([...prepared.source.targets[1]!.positionDeltas!], [0, 3, 0, 0, 4, 0]);
  assert.equal(prepared.source.targets[1]!.normalDeltas, undefined);

  const cpu = morphVertexAttributesCpu(
    fixture.document,
    [fixture.binary],
    { position: 0, normal: 1, targets: [{ position: 2, normal: 3 }, { position: 4 }] },
    prepared.initialWeights,
  );
  const expectedPositions = [...prepared.source.positions].map((value, i) =>
    Math.fround(value + prepared.source.targets[0]!.positionDeltas![i]! * prepared.initialWeights[0]! +
      prepared.source.targets[1]!.positionDeltas![i]! * prepared.initialWeights[1]!));
  assert.equal(cpu.positions.length, expectedPositions.length);
  for (let i = 0; i < expectedPositions.length; i += 1) {
    assert.ok(Math.abs(cpu.positions[i]! - expectedPositions[i]!) <= 1e-6);
  }
  assert.equal(cpu.normals!.length, prepared.source.normals.length);
});

test('uses mesh weights when node has no override and zeroes when neither has weights', () => {
  const fixture = makeFixture();
  const fromMesh = prepareGltfGpuMorphPrimitive(fixture.document, [fixture.binary], {
    meshIndex: 0, primitiveIndex: 0, nodeIndex: 1,
  });
  assert.deepEqual([...fromMesh.initialWeights], [0.25, 0.5]);

  const noDefaults = makeFixture();
  delete noDefaults.document.meshes[0].weights;
  const zero = prepareGltfGpuMorphPrimitive(noDefaults.document, [noDefaults.binary], {
    meshIndex: 0, primitiveIndex: 0,
  });
  assert.deepEqual([...zero.initialWeights], [0, 0]);
  assert.equal(zero.nodeIndex, undefined);
});

test('rejects invalid mesh, primitive, node, and node-to-mesh references', () => {
  const fixture = makeFixture();
  assert.throws(() => prepareGltfGpuMorphPrimitive(fixture.document, [fixture.binary], {
    meshIndex: 1, primitiveIndex: 0,
  }), /meshIndex 1 is out of range/);
  assert.throws(() => prepareGltfGpuMorphPrimitive(fixture.document, [fixture.binary], {
    meshIndex: 0, primitiveIndex: 1,
  }), /primitiveIndex 1 is out of range/);
  assert.throws(() => prepareGltfGpuMorphPrimitive(fixture.document, [fixture.binary], {
    meshIndex: 0, primitiveIndex: 0, nodeIndex: 3,
  }), /nodeIndex 3 is out of range/);
  fixture.document.nodes[1].mesh = 4;
  assert.throws(() => prepareGltfGpuMorphPrimitive(fixture.document, [fixture.binary], {
    meshIndex: 0, primitiveIndex: 0, nodeIndex: 1,
  }), /references mesh 4/);
});

test('rejects absent base NORMAL and unsupported target semantics explicitly', () => {
  const missingNormal = makeFixture();
  delete missingNormal.document.meshes[0].primitives[0].attributes.NORMAL;
  assert.throws(() => prepareGltfGpuMorphPrimitive(missingNormal.document, [missingNormal.binary], {
    meshIndex: 0, primitiveIndex: 0,
  }), /base NORMAL/);

  const unsupported = makeFixture();
  unsupported.document.meshes[0].primitives[0].targets[0].TANGENT = 2;
  assert.throws(() => prepareGltfGpuMorphPrimitive(unsupported.document, [unsupported.binary], {
    meshIndex: 0, primitiveIndex: 0,
  }), /semantic TANGENT is unsupported/);
  delete unsupported.document.meshes[0].primitives[0].targets[0].TANGENT;
  unsupported.document.meshes[0].primitives[0].targets[0].COLOR_0 = 2;
  assert.throws(() => prepareGltfGpuMorphPrimitive(unsupported.document, [unsupported.binary], {
    meshIndex: 0, primitiveIndex: 0,
  }), /semantic COLOR_0 is unsupported/);
});

test('rejects bad accessor indices, format, counts, and non-finite components', () => {
  const badIndex = makeFixture();
  badIndex.document.meshes[0].primitives[0].targets[0].POSITION = 99;
  assert.throws(() => prepareGltfGpuMorphPrimitive(badIndex.document, [badIndex.binary], {
    meshIndex: 0, primitiveIndex: 0,
  }), /missing accessor 99/);

  const badFormat = makeFixture();
  badFormat.document.accessors[0].componentType = 5123;
  assert.throws(() => prepareGltfGpuMorphPrimitive(badFormat.document, [badFormat.binary], {
    meshIndex: 0, primitiveIndex: 0,
  }), /base POSITION must be an unnormalized FLOAT VEC3/);

  const badCount = makeFixture();
  badCount.document.meshes[0].primitives[0].targets[1].POSITION = 5;
  assert.throws(() => prepareGltfGpuMorphPrimitive(badCount.document, [badCount.binary], {
    meshIndex: 0, primitiveIndex: 0,
  }), /count 1 does not match base POSITION count 2/);

  const nonFinite = makeFixture([
    { values: [0, 0, 0, Number.NaN, 0, 0] },
    { values: [0, 0, 1, 0, 0, 1] },
    { values: [1, 0, 0, 2, 0, 0] },
    { values: [0, 1, 0, 0, 1, 0] },
    { values: [0, 3, 0, 0, 4, 0] },
  ]);
  assert.throws(() => prepareGltfGpuMorphPrimitive(nonFinite.document, [nonFinite.binary], {
    meshIndex: 0, primitiveIndex: 0,
  }), /finite Float32/);
});

test('validates weight lengths and aggregate memory limits', () => {
  const badWeights = makeFixture();
  badWeights.document.nodes[0].weights = [1];
  assert.throws(() => prepareGltfGpuMorphPrimitive(badWeights.document, [badWeights.binary], {
    meshIndex: 0, primitiveIndex: 0, nodeIndex: 0,
  }), /length 1 must match target count 2/);

  const fixture = makeFixture();
  assert.throws(() => prepareGltfGpuMorphPrimitive(fixture.document, [fixture.binary], {
    meshIndex: 0, primitiveIndex: 0,
  }, { maxDecodedBytes: 64 }), /maxDecodedBytes/);
  assert.throws(() => prepareGltfGpuMorphPrimitive(fixture.document, [fixture.binary], {
    meshIndex: 0, primitiveIndex: 0,
  }, { maxPreparedBytes: 32 }), /maxPreparedBytes/);
});

test('rejects malformed and unsupported required extensions before morph decode', () => {
  const malformed = makeFixture();
  malformed.document.extensionsRequired = [];
  assert.throws(() => prepareGltfGpuMorphPrimitive(malformed.document, [malformed.binary], {
    meshIndex: 0, primitiveIndex: 0,
  }), /extensionsRequired must contain at least one extension/);

  const invalidName = makeFixture();
  invalidName.document.extensionsRequired = [''];
  assert.throws(() => prepareGltfGpuMorphPrimitive(invalidName.document, [invalidName.binary], {
    meshIndex: 0, primitiveIndex: 0,
  }), /extensionsRequired entries must be non-empty strings/);

  const compressedOnly = makeFixture();
  compressedOnly.document.extensionsUsed = ['KHR_draco_mesh_compression'];
  compressedOnly.document.extensionsRequired = ['KHR_draco_mesh_compression'];
  compressedOnly.document.accessors[0].bufferView = undefined;
  compressedOnly.document.accessors[1].bufferView = undefined;
  compressedOnly.document.meshes[0].primitives[0].extensions = {
    KHR_draco_mesh_compression: { bufferView: 0, attributes: { POSITION: 0, NORMAL: 1 } },
  };
  assert.throws(() => prepareGltfGpuMorphPrimitive(compressedOnly.document, [compressedOnly.binary], {
    meshIndex: 0, primitiveIndex: 0,
  }), /required glTF extensions are unsupported: KHR_draco_mesh_compression/);

  const ordinary = makeFixture();
  const prepared = prepareGltfGpuMorphPrimitive(ordinary.document, [ordinary.binary], {
    meshIndex: 0, primitiveIndex: 0,
  });
  assert.deepEqual([...prepared.source.positions], [0, 0, 0, 1, 0, 0]);
});

test('rejects Draco without core fallback and uses core accessors when fallback is present', () => {
  const compressedOnly = makeFixture();
  compressedOnly.document.extensionsUsed = ['KHR_draco_mesh_compression'];
  compressedOnly.document.accessors[0].bufferView = undefined;
  compressedOnly.document.accessors[1].bufferView = undefined;
  compressedOnly.document.meshes[0].primitives[0].extensions = {
    KHR_draco_mesh_compression: { bufferView: 0, attributes: { POSITION: 0, NORMAL: 1 } },
  };
  assert.throws(() => prepareGltfGpuMorphPrimitive(compressedOnly.document, [compressedOnly.binary], {
    meshIndex: 0, primitiveIndex: 0,
  }), /POSITION accessor 0 has no core fallback data for KHR_draco_mesh_compression/);

  const withFallback = makeFixture();
  withFallback.document.extensionsUsed = ['KHR_draco_mesh_compression'];
  withFallback.document.meshes[0].primitives[0].extensions = {
    KHR_draco_mesh_compression: { bufferView: 0, attributes: { POSITION: 0, NORMAL: 1 } },
  };
  const prepared = prepareGltfGpuMorphPrimitive(withFallback.document, [withFallback.binary], {
    meshIndex: 0, primitiveIndex: 0,
  });
  assert.deepEqual([...prepared.source.positions], [0, 0, 0, 1, 0, 0]);
  assert.deepEqual([...prepared.source.normals], [0, 0, 1, 0, 0, 1]);
});

test('checks POSITION bounds against sparse-substituted accessor values', () => {
  const fixture = makeFixture();
  const sparseIndexOffset = fixture.binary.byteLength;
  const sparseValuesOffset = (sparseIndexOffset + 4) & ~3;
  const binary = new Uint8Array(sparseValuesOffset + 12);
  binary.set(fixture.binary);
  binary[sparseIndexOffset] = 1;
  const view = new DataView(binary.buffer);
  view.setFloat32(sparseValuesOffset, 3, true);
  view.setFloat32(sparseValuesOffset + 4, 0, true);
  view.setFloat32(sparseValuesOffset + 8, 0, true);
  fixture.document.buffers[0].byteLength = binary.byteLength;
  fixture.document.bufferViews.push(
    { buffer: 0, byteOffset: sparseIndexOffset, byteLength: 1 },
    { buffer: 0, byteOffset: sparseValuesOffset, byteLength: 12 },
  );
  const position = fixture.document.accessors[0];
  delete position.bufferView;
  position.sparse = {
    count: 1,
    indices: { bufferView: 6, componentType: 5121 },
    values: { bufferView: 7 },
  };
  position.max = [3, 0, 0];

  const prepared = prepareGltfGpuMorphPrimitive(fixture.document, [binary], {
    meshIndex: 0, primitiveIndex: 0,
  });
  assert.deepEqual([...prepared.source.positions], [0, 0, 0, 3, 0, 0]);

  position.max = [2, 0, 0];
  assert.throws(() => prepareGltfGpuMorphPrimitive(fixture.document, [binary], {
    meshIndex: 0, primitiveIndex: 0,
  }), /base POSITION min\/max bounds do not match accessor data/);
});

test('requires finite VEC3 min/max bounds for base and target POSITION accessors', () => {
  const missingBaseBounds = makeFixture();
  delete missingBaseBounds.document.accessors[0].min;
  assert.throws(() => prepareGltfGpuMorphPrimitive(missingBaseBounds.document, [missingBaseBounds.binary], {
    meshIndex: 0, primitiveIndex: 0,
  }), /base POSITION accessor requires VEC3 min and max bounds/);

  const missingTargetBounds = makeFixture();
  delete missingTargetBounds.document.accessors[2].max;
  assert.throws(() => prepareGltfGpuMorphPrimitive(missingTargetBounds.document, [missingTargetBounds.binary], {
    meshIndex: 0, primitiveIndex: 0,
  }), /target 0 POSITION accessor requires VEC3 min and max bounds/);

  const invalidBounds = makeFixture();
  invalidBounds.document.accessors[0].min = [0, 0, Infinity];
  assert.throws(() => prepareGltfGpuMorphPrimitive(invalidBounds.document, [invalidBounds.binary], {
    meshIndex: 0, primitiveIndex: 0,
  }), /min\/max bounds must be finite ordered FLOAT VEC3 values/);

  const mismatchedBaseBounds = makeFixture();
  mismatchedBaseBounds.document.accessors[0].max = [0.5, 0, 0];
  assert.throws(() => prepareGltfGpuMorphPrimitive(mismatchedBaseBounds.document, [mismatchedBaseBounds.binary], {
    meshIndex: 0, primitiveIndex: 0,
  }), /base POSITION min\/max bounds do not match accessor data/);

  const mismatchedTargetBounds = makeFixture();
  mismatchedTargetBounds.document.accessors[2].min = [0, 0, 0];
  assert.throws(() => prepareGltfGpuMorphPrimitive(mismatchedTargetBounds.document, [mismatchedTargetBounds.binary], {
    meshIndex: 0, primitiveIndex: 0,
  }), /target 0 POSITION min\/max bounds do not match accessor data/);
});
