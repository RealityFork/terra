import assert from 'node:assert/strict';
import test from 'node:test';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import { parseAnimatedTexturedSceneGLB } from '../src/terra/gltf/gltf-textured-scene.ts';
import {
  GltfLocalFilesError,
  parseAnimatedSceneGltfFiles,
  parseTexturedSceneGltfFiles,
  resolveLocalGltfFilesToGlb,
  type GltfLocalResourceFile,
} from '../src/terra/gltf/gltf-local-files.ts';

function bytesFromHex(hex: string): Uint8Array {
  return Uint8Array.from(hex.match(/[0-9a-f]{2}/gi) ?? [], (value) => Number.parseInt(value, 16));
}

function fixture(): {
  gltf: Blob;
  resources: GltfLocalResourceFile[];
  expectedPositions: Float32Array;
  imageBytes: Uint8Array;
} {
  const positions = new Float32Array([
    -1, -1, 0,
     1, -1, 0,
     0,  1, 0,
  ]);
  const uv = new Float32Array([0, 0, 1, 0, 0.5, 1]);
  const png = Uint8Array.from(Buffer.from(
    'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+/AioAAAAASUVORK5CYII=',
    'base64',
  ));
  const gltf = {
    asset: { version: '2.0' },
    buffers: [
      { uri: 'assets/mesh%20data.bin', byteLength: positions.byteLength },
      { uri: 'assets/uv.bin', byteLength: uv.byteLength },
    ],
    bufferViews: [
      { buffer: 0, byteOffset: 0, byteLength: positions.byteLength, target: 34962 },
      { buffer: 1, byteOffset: 0, byteLength: uv.byteLength, target: 34962 },
    ],
    accessors: [
      { bufferView: 0, componentType: 5126, count: 3, type: 'VEC3', min: [-1, -1, 0], max: [1, 1, 0] },
      { bufferView: 1, componentType: 5126, count: 3, type: 'VEC2' },
    ],
    images: [{ uri: 'textures/albedo.png' }],
    textures: [{ source: 0 }],
    materials: [{ pbrMetallicRoughness: { baseColorTexture: { index: 0 } } }],
    meshes: [{ primitives: [{ attributes: { POSITION: 0, TEXCOORD_0: 1 }, material: 0 }] }],
    nodes: [{ mesh: 0 }],
    scenes: [{ nodes: [0] }],
    scene: 0,
  };
  return {
    gltf: new Blob([JSON.stringify(gltf)], { type: 'model/gltf+json' }),
    resources: [
      { path: 'assets/mesh data.bin', blob: new Blob([positions.buffer]) },
      { path: 'assets/uv.bin', blob: new Blob([uv.buffer]) },
      { path: 'textures/albedo.png', blob: new Blob([png], { type: 'image/png' }) },
    ],
    expectedPositions: positions,
    imageBytes: png,
  };
}

function animatedPunctualLightFixture(): { gltf: Blob; resource: GltfLocalResourceFile } {
  const positions = [0, 0, 0, 1, 0, 0, 0, 1, 0];
  const times = [0, 1];
  const translations = [1, 0, 0, 3, 2, 0];
  const binary = new Float32Array([...positions, ...times, ...translations]);
  const document = {
    asset: { version: '2.0' },
    extensionsUsed: ['KHR_lights_punctual', 'EXT_local_fixture_metadata'],
    extensionsRequired: ['KHR_lights_punctual'],
    extensions: {
      KHR_lights_punctual: {
        lights: [{ name: 'key light', type: 'point', color: [0.25, 0.5, 1], intensity: 2, range: 8 }],
      },
      EXT_local_fixture_metadata: { preserve: { nested: ['opaque', 17, true] } },
    },
    buffers: [{ uri: 'assets/scene.bin', byteLength: binary.byteLength }],
    bufferViews: [
      { buffer: 0, byteOffset: 0, byteLength: positions.length * 4, target: 34962 },
      { buffer: 0, byteOffset: positions.length * 4, byteLength: times.length * 4 },
      { buffer: 0, byteOffset: (positions.length + times.length) * 4, byteLength: translations.length * 4 },
    ],
    accessors: [
      { bufferView: 0, componentType: 5126, count: 3, type: 'VEC3', min: [0, 0, 0], max: [1, 1, 0] },
      { bufferView: 1, componentType: 5126, count: 2, type: 'SCALAR', min: [0], max: [1] },
      { bufferView: 2, componentType: 5126, count: 2, type: 'VEC3' },
    ],
    meshes: [{ name: 'animated light carrier', primitives: [{ attributes: { POSITION: 0 } }] }],
    nodes: [
      { name: 'root', translation: [10, 0, 0], children: [1] },
      { name: 'animated mesh and light', translation: [1, 0, 0], mesh: 0, extensions: { KHR_lights_punctual: { light: 0 } } },
    ],
    scenes: [{ nodes: [0] }],
    scene: 0,
    animations: [{
      name: 'move mesh and light',
      samplers: [{ input: 1, output: 2, interpolation: 'LINEAR' }],
      channels: [{ sampler: 0, target: { node: 1, path: 'translation' } }],
    }],
  };
  const bytes = new Uint8Array(binary.buffer.slice(0));
  return {
    gltf: new Blob([JSON.stringify(document)], { type: 'model/gltf+json' }),
    resource: { path: 'models/assets/scene.bin', blob: new Blob([bytes]) },
  };
}

test('resolves external animation buffers and imports animated nodes with required KHR_lights_punctual', async () => {
  const source = animatedPunctualLightFixture();
  const resources = [source.resource];
  const converted = parseGLB(await resolveLocalGltfFilesToGlb(source.gltf, resources, { gltfPath: 'models/scene.gltf' }));
  const convertedDocument = converted.json as Record<string, any>;
  assert.deepEqual(convertedDocument.extensions, JSON.parse(await source.gltf.text()).extensions);
  assert.deepEqual(convertedDocument.nodes[1].extensions, { KHR_lights_punctual: { light: 0 } });
  assert.equal(convertedDocument.animations[0].channels[0].target.node, 1);

  const loaded = await parseAnimatedSceneGltfFiles(source.gltf, resources, undefined, {
    gltfPath: 'models/scene.gltf',
    punctualLightsHandling: 'external',
  });
  const root = loaded.scene.getNode(0)!;
  const animated = loaded.scene.getNode(1)!;
  assert.equal(loaded.animations.length, 1);
  assert.equal(loaded.scene.meshInstances.length, 1);
  assert.equal(loaded.scene.meshInstances[0]!.node, animated);
  assert.equal(loaded.punctualLights?.status, 'parsed');
  assert.deepEqual(loaded.punctualLights?.nodeBindings.map((binding) => [binding.nodeIndex, binding.lightIndex]), [[1, 0]]);
  assert.equal(loaded.scene.getNode(loaded.punctualLights!.nodeBindings[0]!.nodeIndex), animated);
  assert.equal(loaded.punctualLights?.lights[0]?.name, 'key light');
  assert.equal(loaded.punctualLights?.extensionSupport.unsupportedOptional[0], 'EXT_local_fixture_metadata');

  loaded.animations[0]!.update(0);
  assert.deepEqual(Array.from(root.worldMatrix.slice(12, 15)), [10, 0, 0]);
  assert.deepEqual(Array.from(animated.worldMatrix.slice(12, 15)), [11, 0, 0]);
  loaded.animations[0]!.update(0.5);
  assert.deepEqual(Array.from(animated.worldMatrix.slice(12, 15)), [12, 1, 0]);
  loaded.animations[0]!.update(1);
  assert.deepEqual(Array.from(animated.worldMatrix.slice(12, 15)), [13, 2, 0]);
});

test('textured animated GLB importer keeps default extension rejection and explicitly handles required punctual lights', async () => {
  const source = animatedPunctualLightFixture();
  const glb = await resolveLocalGltfFilesToGlb(source.gltf, [source.resource], { gltfPath: 'models/scene.gltf' });
  await assert.rejects(parseAnimatedTexturedSceneGLB(glb), /Unsupported required glTF extension.*KHR_lights_punctual/);
  const loaded = await parseAnimatedTexturedSceneGLB(glb, { punctualLightsHandling: 'external' });
  try {
    const animated = loaded.scene.getNode(1)!;
    assert.equal(loaded.animations.length, 1);
    assert.equal(loaded.punctualLights?.nodeBindings[0]?.nodeIndex, 1);
    assert.equal(loaded.scene.meshInstances[0]?.node, animated);
    loaded.animations[0]!.update(0.5);
    assert.deepEqual(Array.from(animated.worldMatrix.slice(12, 15)), [12, 1, 0]);
  } finally {
    loaded.dispose();
  }
});

test('preserves unknown KHR extension payloads and declarations through conversion with explicit diagnostics', async () => {
  const source = animatedPunctualLightFixture();
  await assert.rejects(
    parseAnimatedSceneGltfFiles(source.gltf, [source.resource], undefined, { gltfPath: 'models/scene.gltf' }),
    /Unsupported required glTF extension.*KHR_lights_punctual/,
  );
  const json = JSON.parse(await source.gltf.text()) as Record<string, any>;
  const optionalName = 'KHR_materials_future_example';
  json.extensionsUsed.push(optionalName);
  json.extensions[optionalName] = { opaque: { keep: [9, 'value', { nested: true }] } };
  const optionalInput = new Blob([JSON.stringify(json)]);
  const optionalGlb = parseGLB(await resolveLocalGltfFilesToGlb(optionalInput, [source.resource], { gltfPath: 'models/scene.gltf' }));
  const optionalDocument = optionalGlb.json as Record<string, any>;
  assert.deepEqual(optionalDocument.extensionsUsed, json.extensionsUsed);
  assert.deepEqual(optionalDocument.extensionsRequired, json.extensionsRequired);
  assert.deepEqual(optionalDocument.extensions[optionalName], json.extensions[optionalName]);

  const loaded = await parseAnimatedSceneGltfFiles(optionalInput, [source.resource], undefined, {
    gltfPath: 'models/scene.gltf',
    punctualLightsHandling: 'external',
  });
  assert.deepEqual(loaded.punctualLights?.extensionSupport.unsupportedOptional, ['EXT_local_fixture_metadata', optionalName]);

  const requiredName = 'KHR_materials_future_required_example';
  json.extensionsUsed.push(requiredName);
  json.extensionsRequired.push(requiredName);
  json.extensions[requiredName] = { opaque: { keep: ['required'] } };
  const requiredInput = new Blob([JSON.stringify(json)]);
  const requiredGlb = parseGLB(await resolveLocalGltfFilesToGlb(requiredInput, [source.resource], { gltfPath: 'models/scene.gltf' }));
  const requiredDocument = requiredGlb.json as Record<string, any>;
  assert.deepEqual(requiredDocument.extensionsUsed, json.extensionsUsed);
  assert.deepEqual(requiredDocument.extensionsRequired, json.extensionsRequired);
  assert.deepEqual(requiredDocument.extensions[requiredName], json.extensions[requiredName]);
  await assert.rejects(
    parseAnimatedSceneGltfFiles(requiredInput, [source.resource], undefined, {
      gltfPath: 'models/scene.gltf',
      punctualLightsHandling: 'external',
    }),
    new RegExp('Unsupported required glTF extension.*' + requiredName),
  );
});

test('resolves multiple explicit local buffers and an external image through the textured GLB importer', async () => {
  const source = fixture();
  let decodedBytes = 0;
  let decodedType = '';
  let closes = 0;
  const bitmap = {
    width: 1,
    height: 1,
    close: () => { closes += 1; },
  } as unknown as ImageBitmap;
  const scene = await parseTexturedSceneGltfFiles(source.gltf, source.resources, {
    createImageBitmap: async (blob) => {
      decodedBytes = blob.size;
      decodedType = blob.type;
      return bitmap;
    },
  });
  try {
    assert.equal(scene.scene.meshInstances.length, 1);
    assert.equal(scene.primitives.length, 1);
    assert.deepEqual(scene.primitives[0]!.positions, source.expectedPositions);
    assert.equal(scene.primitives[0]!.attributes.TEXCOORD_0!.count, 3);
    assert.equal(scene.textureImages.textures.length, 1);
    assert.equal(scene.textureImages.textures[0]!.image, bitmap);
    assert.equal(decodedBytes, source.imageBytes.byteLength);
    assert.equal(decodedType, 'image/png');
  } finally {
    scene.dispose();
  }
  assert.equal(closes, 1);
});

test('conversion embeds resolved resources in a conventional GLB while preserving texture image bytes', async () => {
  const source = fixture();
  const glb = await resolveLocalGltfFilesToGlb(source.gltf, source.resources);
  const parsed = parseGLB(glb);
  assert.equal((parsed.json.buffers as Array<{ uri?: string }>)[0]!.uri, undefined);
  assert.equal((parsed.json.buffers as unknown[]).length, 1);
  assert.equal((parsed.json.images as Array<{ uri?: string; bufferView?: number }>)[0]!.uri, undefined);
  assert.equal((parsed.json.images as Array<{ bufferView?: number }>)[0]!.bufferView, 2);
  assert.ok(parsed.bin);
  const view = (parsed.json.bufferViews as Array<{ byteOffset?: number; byteLength: number }>)[2]!;
  assert.deepEqual(
    parsed.bin!.subarray(view.byteOffset ?? 0, (view.byteOffset ?? 0) + view.byteLength),
    source.imageBytes,
  );
});

test('GLB header/JSON overhead is part of the aggregate limit before resource reads', async () => {
  const bytes = new Uint8Array([1, 2, 3, 4]);
  const resourceBlob = new Blob([bytes]);
  let reads = 0;
  Object.defineProperty(resourceBlob, 'arrayBuffer', {
    value: async () => {
      reads += 1;
      return bytes.buffer;
    },
  });
  const jsonBlob = new Blob([JSON.stringify({
    asset: { version: '2.0' },
    buffers: [{ uri: 'data.bin', byteLength: bytes.byteLength }],
  })]);
  await assert.rejects(
    resolveLocalGltfFilesToGlb(jsonBlob, [{ path: 'data.bin', blob: resourceBlob }], {
      maxTotalResourceBytes: bytes.byteLength,
    }),
    /resolved GLB exceeds maxTotalResourceBytes/,
  );
  assert.equal(reads, 0);
});

test('aggregate size and bufferView range preflight fail before reading any resource Blob', async () => {
  const source = fixture();
  let resourceReads = 0;
  const tracked = source.resources.map((resource) => {
    Object.defineProperty(resource.blob, 'arrayBuffer', {
      value: async () => {
        resourceReads += 1;
        throw new Error('resource should not be read during preflight failure');
      },
    });
    return resource;
  });
  await assert.rejects(
    resolveLocalGltfFilesToGlb(source.gltf, tracked, { maxTotalResourceBytes: 64 }),
    /maxTotalResourceBytes/,
  );
  assert.equal(resourceReads, 0);

  const malformedSource = fixture();
  let malformedReads = 0;
  const malformedResources = malformedSource.resources.map((resource) => {
    Object.defineProperty(resource.blob, 'arrayBuffer', {
      value: async () => {
        malformedReads += 1;
        throw new Error('bufferView preflight must run before reads');
      },
    });
    return resource;
  });
  const malformed = JSON.parse(await malformedSource.gltf.text()) as Record<string, unknown>;
  const views = malformed.bufferViews as Array<Record<string, unknown>>;
  views[0]!.byteLength = 37;
  await assert.rejects(
    resolveLocalGltfFilesToGlb(new Blob([JSON.stringify(malformed)]), malformedResources),
    /range is invalid/,
  );
  assert.equal(malformedReads, 0);
});

test('escaped URI delimiters identify local filenames without treating them as query or fragment', async () => {
  const source = fixture();
  const doc = JSON.parse(await source.gltf.text()) as Record<string, any>;
  doc.buffers[0].uri = 'assets/mesh%23draft%3F1.bin';
  doc.images[0].uri = 'textures/albedo%23draft%3F1.png';
  const resources = source.resources.map(resource => ({
    path: 'models#local/' + (resource.path === 'assets/mesh data.bin' ? 'assets/mesh#draft?1.bin' :
      resource.path === 'textures/albedo.png' ? 'textures/albedo#draft?1.png' : resource.path),
    blob: resource.blob,
  }));
  const glb = await resolveLocalGltfFilesToGlb(new Blob([JSON.stringify(doc)]), resources, { gltfPath: 'models#local/scene?version.gltf' });
  const parsed = parseGLB(glb);
  assert.ok(parsed.bin);
  const output = parsed.json as Record<string, any>;
  const imageView = output.bufferViews[output.images[0].bufferView];
  assert.deepEqual(parsed.bin!.subarray(imageView.byteOffset, imageView.byteOffset + imageView.byteLength), source.imageBytes);
  assert.equal(output.buffers[0].uri, undefined);
});

test('rejects network, absolute, traversal, malformed and unresolved URI paths before import', async () => {
  const source = fixture();
  const json = JSON.parse(await source.gltf.text()) as Record<string, unknown>;
  const buffers = json.buffers as Array<Record<string, unknown>>;
  const original = buffers[0]!.uri;
  for (const bad of [
    '../outside.bin',
    '%2e%2e/outside.bin',
    '/absolute.bin',
    'C:/drive.bin',
    'https://example.invalid/a.bin',
    'bad%ZZ.bin',
    'assets/mesh.bin?revision=1',
    'assets/mesh.bin#part',
    'assets%2Fmesh.bin',
    'assets%5cmesh.bin',
    '%2e%2e%2foutside.bin',
    'assets/%2E%2E/outside.bin',
    '%00bad.bin',
    'https%3A//example.invalid/a.bin',
  ]) {
    buffers[0]!.uri = bad;
    const input = new Blob([JSON.stringify(json)]);
    await assert.rejects(
      resolveLocalGltfFilesToGlb(input, source.resources),
      GltfLocalFilesError,
      bad,
    );
  }
  buffers[0]!.uri = original;
  const missing = source.resources.filter((resource) => resource.path !== 'assets/uv.bin');
  await assert.rejects(
    resolveLocalGltfFilesToGlb(source.gltf, missing),
    /was not supplied/,
  );
});

test('rejects duplicate resource paths and enforces per-file and aggregate byte limits', async () => {
  const source = fixture();
  const duplicate = [...source.resources, source.resources[0]!];
  await assert.rejects(resolveLocalGltfFilesToGlb(source.gltf, duplicate), /ambiguous supplied path/);
  await assert.rejects(
    resolveLocalGltfFilesToGlb(source.gltf, source.resources, { maxResourceFileBytes: 8 }),
    /maxResourceFileBytes/,
  );
  await assert.rejects(
    resolveLocalGltfFilesToGlb(source.gltf, source.resources, { maxTotalResourceBytes: 64 }),
    /maxTotalResourceBytes/,
  );
  await assert.rejects(
    resolveLocalGltfFilesToGlb(source.gltf, source.resources, { maxGltfFileBytes: 8 }),
    /gltfFile byteLength/,
  );
});

test('resolves URIs relative to the selected .gltf package path', async () => {
  const source = fixture();
  const nested = source.resources.map((resource) => ({
    path: 'models/' + resource.path,
    blob: resource.blob,
  }));
  const glb = await resolveLocalGltfFilesToGlb(source.gltf, nested, { gltfPath: 'models/scene.gltf' });
  assert.equal((parseGLB(glb).json.buffers as unknown[]).length, 1);
});

test('closes an earlier decoded image if a later external texture fails to decode', async () => {
  const source = fixture();
  const gltf = JSON.parse(await source.gltf.text()) as Record<string, unknown>;
  const images = gltf.images as Array<Record<string, unknown>>;
  const textures = gltf.textures as Array<Record<string, unknown>>;
  images.push({ uri: 'textures/second.png' });
  textures.push({ source: 1 });
  const secondPng = new Blob([source.imageBytes], { type: 'image/png' });
  let closes = 0;
  let calls = 0;
  await assert.rejects(
    parseTexturedSceneGltfFiles(new Blob([JSON.stringify(gltf)]), [
      ...source.resources,
      { path: 'textures/second.png', blob: secondPng },
    ], {
      createImageBitmap: async () => {
        calls += 1;
        if (calls === 2) throw new Error('synthetic decode failure');
        return { width: 1, height: 1, close: () => { closes += 1; } } as unknown as ImageBitmap;
      },
    }),
    /synthetic decode failure/,
  );
  assert.equal(calls, 2);
  assert.equal(closes, 1);
});

test('rejects malformed data URIs and bufferView ranges outside their declared source buffer', async () => {
  const source = fixture();
  const json = JSON.parse(await source.gltf.text()) as Record<string, unknown>;
  const buffers = json.buffers as Array<Record<string, unknown>>;
  buffers[0]!.uri = 'data:application/octet-stream;base64,%%%';
  await assert.rejects(
    resolveLocalGltfFilesToGlb(new Blob([JSON.stringify(json)]), source.resources),
    /malformed (base64|percent encoding)/,
  );

  const malformed = JSON.parse(await source.gltf.text()) as Record<string, unknown>;
  const views = malformed.bufferViews as Array<Record<string, unknown>>;
  views[0]!.byteOffset = 32;
  await assert.rejects(
    resolveLocalGltfFilesToGlb(new Blob([JSON.stringify(malformed)]), source.resources),
    /range is invalid/,
  );

  const accessorSource = fixture();
  const accessorDocument = JSON.parse(await accessorSource.gltf.text()) as Record<string, unknown>;
  const accessors = accessorDocument.accessors as Array<Record<string, unknown>>;
  accessors[0]!.byteOffset = 4;
  await assert.rejects(
    parseTexturedSceneGltfFiles(new Blob([JSON.stringify(accessorDocument)]), accessorSource.resources, {
      createImageBitmap: async () => ({ width: 1, height: 1, close() {} } as unknown as ImageBitmap),
    }),
    /data exceeds bufferView bounds/,
  );
});

test('converts inline base64 binary and image resources through the real textured GLTF importer', async () => {
  const source = fixture();
  const json = JSON.parse(await source.gltf.text()) as Record<string, any>;
  const positionsBytes = new Uint8Array(
    source.expectedPositions.buffer,
    source.expectedPositions.byteOffset,
    source.expectedPositions.byteLength,
  );
  json.buffers[0].uri = 'data:application/octet-stream;base64,' + Buffer.from(positionsBytes).toString('base64');
  json.images[0].uri = 'data:image/png;base64,' + Buffer.from(source.imageBytes).toString('base64');
  json.images[0].mimeType = 'image/png';
  const resources = source.resources.filter((resource) =>
    resource.path !== 'assets/mesh data.bin' && resource.path !== 'textures/albedo.png');
  let decodedBytes: Uint8Array | undefined;
  let decodedMime = '';
  const scene = await parseTexturedSceneGltfFiles(new Blob([JSON.stringify(json)]), resources, {
    createImageBitmap: async (blob) => {
      decodedBytes = new Uint8Array(await blob.arrayBuffer());
      decodedMime = blob.type;
      return { width: 1, height: 1, close() {} } as unknown as ImageBitmap;
    },
  });
  try {
    assert.deepEqual(scene.primitives[0]!.positions, source.expectedPositions);
    assert.equal(decodedMime, 'image/png');
    assert.deepEqual(decodedBytes, source.imageBytes);
  } finally {
    scene.dispose();
  }
});

test('loads gltf-buffer data URIs and ignores trailing resource bytes within declared buffer bounds', async () => {
  const source = fixture();
  const document = JSON.parse(await source.gltf.text()) as Record<string, any>;
  const positions = new Uint8Array(source.expectedPositions.buffer);
  const padded = new Uint8Array(positions.byteLength + 8);
  padded.set(positions);
  padded.fill(0xff, positions.byteLength);

  for (const embedded of [true, false]) {
    document.buffers[0].uri = embedded
      ? 'data:application/gltf-buffer;base64,' + Buffer.from(padded).toString('base64')
      : 'assets/mesh%20data.bin';
    const resources = source.resources.map((resource) => resource.path === 'assets/mesh data.bin'
      ? { ...resource, blob: new Blob([padded]) }
      : resource);
    const scene = await parseTexturedSceneGltfFiles(new Blob([JSON.stringify(document)]), resources, {
      createImageBitmap: async () => ({ width: 1, height: 1, close() {} } as unknown as ImageBitmap),
    });
    try {
      assert.deepEqual(scene.primitives[0]!.positions, source.expectedPositions);
      assert.deepEqual(Array.from(scene.primitives[0]!.attributes.TEXCOORD_0!.values), [0, 0, 1, 0, 0.5, 1]);
    } finally {
      scene.dispose();
    }
    document.bufferViews[0].byteOffset = 4;
    await assert.rejects(resolveLocalGltfFilesToGlb(new Blob([JSON.stringify(document)]), resources), /range is invalid/);
    document.bufferViews[0].byteOffset = 0;
    document.buffers[0].byteLength = padded.byteLength + 1;
    await assert.rejects(resolveLocalGltfFilesToGlb(new Blob([JSON.stringify(document)]), resources), /declared .* resource has/);
    document.buffers[0].byteLength = positions.byteLength;
  }

  document.buffers[0].uri = 'data:application/gltf-buffer;base64,' + Buffer.from(padded).toString('base64');
  await assert.rejects(
    resolveLocalGltfFilesToGlb(new Blob([JSON.stringify(document)]), source.resources, { maxResourceFileBytes: positions.byteLength }),
    /decoded data exceeds maxResourceFileBytes/,
  );
  document.images[0].uri = document.buffers[0].uri;
  await assert.rejects(
    resolveLocalGltfFilesToGlb(new Blob([JSON.stringify(document)]), source.resources),
    /images\[0\].uri data URI must use image\/png, image\/jpeg, or image\/ktx2/,
  );
});

test('percent-escaped inline PNG and JPEG data URIs preserve bytes, MIME and budgets', async () => {
  const source = fixture();
  const document = JSON.parse(await source.gltf.text()) as Record<string, any>;
  const escape = (data: Uint8Array) => [...Buffer.from(data).toString('base64')]
    .map(char => '%' + char.charCodeAt(0).toString(16).padStart(2, '0')).join('');
  // Images are valid 1x1 PNG/JPEG files; browser image decoding remains stubbed.
  for (const [mime, imageBytes] of [
    ['image/png', source.imageBytes],
    ['image/jpeg', Uint8Array.from(Buffer.from('/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDABALDA4MChAODQ4SERATGCgaGBYWGDEjJR0oOjM9PDkzODdASFxOQERXRTc4UG1RV19iZ2hnPk1xeXBkeFxlZ2P/2wBDARESEhgVGC8aGi9jQjhCY2NjY2NjY2NjY2NjY2NjY2NjY2NjY2NjY2NjY2NjY2NjY2NjY2NjY2NjY2NjY2NjY2P/wAARCAABAAEDASIAAhEBAxEB/8QAHwAAAQUBAQEBAQEAAAAAAAAAAAECAwQFBgcICQoL/8QAtRAAAgEDAwIEAwUFBAQAAAF9AQIDAAQRBRIhMUEGE1FhByJxFDKBkaEII0KxwRVS0fAkM2JyggkKFhcYGRolJicoKSo0NTY3ODk6Q0RFRkdISUpTVFVWV1hZWmNkZWZnaGlqc3R1dnd4eXqDhIWGh4iJipKTlJWWl5iZmqKjpKWmp6ipqrKztLW2t7i5usLDxMXGx8jJytLT1NXW19jZ2uHi4+Tl5ufo6erx8vP09fb3+Pn6/8QAHwEAAwEBAQEBAQEBAQAAAAAAAAECAwQFBgcICQoL/8QAtREAAgECBAQDBAcFBAQAAQJ3AAECAxEEBSExBhJBUQdhcRMiMoEIFEKRobHBCSMzUvAVYnLRChYkNOEl8RcYGRomJygpKjU2Nzg5OkNERUZHSElKU1RVVldYWVpjZGVmZ2hpanN0dXZ3eHl6goOEhYaHiImKkpOUlZaXmJmaoqOkpaanqKmqsrO0tba3uLm6wsPExcbHyMnK0tPU1dbX2Nna4uPk5ebn6Onq8vP09fb3+Pn6/9oADAMBAAIRAxEAPwClRRRXtHjn/9k=', 'base64'))],
  ] as const) {
    document.images[0].uri = 'data:' + mime + ';base64,' + escape(imageBytes);
    document.images[0].mimeType = mime;
    const captures: Array<{ type: string; bytes: Uint8Array }> = [];
    const scene = await parseTexturedSceneGltfFiles(new Blob([JSON.stringify(document)]), source.resources, {
      createImageBitmap: async blob => {
        captures.push({ type: blob.type, bytes: new Uint8Array(await blob.arrayBuffer()) });
        return { width: 1, height: 1, close() {} } as unknown as ImageBitmap;
      },
    });
    try {
      assert.deepEqual(scene.primitives[0]!.positions, source.expectedPositions);
      assert.equal(captures[0]!.type, mime);
      assert.deepEqual(captures[0]!.bytes, imageBytes);
    } finally { scene.dispose(); }
    const imageOnly = new Blob([JSON.stringify({ asset: { version: '2.0' }, images: [document.images[0]] })]);
    await assert.rejects(resolveLocalGltfFilesToGlb(imageOnly, [],
      { maxResourceFileBytes: imageBytes.length - 1 }), /images\[0\].*maxResourceFileBytes/);
  }

  document.images[0].uri = 'data:image/png;base64,%FF';
  document.images[0].mimeType = 'image/png';
  await assert.rejects(resolveLocalGltfFilesToGlb(new Blob([JSON.stringify(document)]), source.resources), /percent encoding/);
  document.images[0].uri = 'data:image/png;base64,%41%42%3D%3D';
  await assert.rejects(resolveLocalGltfFilesToGlb(new Blob([JSON.stringify(document)]), source.resources), /non-canonical base64/);
  document.images[0].uri = 'data:image/png;base64,%41%41%3D%';
  await assert.rejects(resolveLocalGltfFilesToGlb(new Blob([JSON.stringify(document)]), source.resources), /percent encoding/);
});

test('packs external and inline BasisU resources alongside a bufferView image', async () => {
  // Packing preserves the container bytes. Decode and format validation belong to the importer.
  const bytes = new Uint8Array([0xab, 0x4b, 0x54, 0x58, 0x20, 0x32, 0x30, 0xbb, 0x0d, 0x0a, 0x1a, 0x0a]);
  const encoded = Buffer.from(bytes).toString('base64');
  const textures = [0, 1, 2].map(source => ({ extensions: { KHR_texture_basisu: { source } } }));
  const makeDocument = (mimeType = 'image/ktx2') => new Blob([JSON.stringify({
    asset: { version: '2.0' },
    extensionsUsed: ['KHR_texture_basisu'],
    extensionsRequired: ['KHR_texture_basisu'],
    buffers: [{ uri: 'data:application/octet-stream;base64,' + encoded, byteLength: bytes.byteLength }],
    bufferViews: [{ buffer: 0, byteLength: bytes.byteLength }],
    images: [
      { bufferView: 0, mimeType: 'image/ktx2' },
      { uri: 'basis%20color.KTX2' },
      { uri: 'data:image/ktx2;base64,' + encoded, mimeType },
    ],
    textures,
  })]);
  const resources = [{ path: 'models/basis color.KTX2', blob: new Blob([bytes]) }];
  const options = { gltfPath: 'models/scene.gltf' };
  const { json, bin } = parseGLB(await resolveLocalGltfFilesToGlb(makeDocument(), resources, options));
  assert.deepEqual(json.images, [0, 1, 2].map(bufferView => ({ bufferView, mimeType: 'image/ktx2' })));
  assert.deepEqual(json.textures, textures);
  assert.deepEqual(json.extensionsUsed, ['KHR_texture_basisu']);
  assert.deepEqual(json.extensionsRequired, ['KHR_texture_basisu']);
  assert.deepEqual(bin, new Uint8Array([...bytes, ...bytes, ...bytes]));
  await assert.rejects(resolveLocalGltfFilesToGlb(makeDocument('image/png'), resources, options),
    /mimeType must match its data URI MIME type/);
  const imageOnly = new Blob([JSON.stringify({
    asset: { version: '2.0' },
    images: [{ uri: 'data:image/ktx2;base64,' + encoded }],
  })]);
  await assert.rejects(resolveLocalGltfFilesToGlb(imageOnly, [], { maxResourceFileBytes: bytes.byteLength - 1 }),
    /images\[0\].*maxResourceFileBytes/);
});

test('validates data URI MIME/base64 and decoded byte limits before allocation', async () => {
  const bytes = new Uint8Array([1, 2, 3, 4]);
  const uri = 'data:application/octet-stream;base64,' + Buffer.from(bytes).toString('base64');
  const makeJson = (bufferUri: string, length = bytes.byteLength) => new Blob([JSON.stringify({
    asset: { version: '2.0' },
    buffers: [{ uri: bufferUri, byteLength: length }],
  })]);
  await assert.rejects(
    resolveLocalGltfFilesToGlb(makeJson(uri), [], { maxResourceFileBytes: 3 }),
    /decoded data exceeds maxResourceFileBytes/,
  );
  await assert.rejects(
    resolveLocalGltfFilesToGlb(makeJson('data:image/png;base64,' + Buffer.from(bytes).toString('base64')), []),
    /buffers\[0\].uri data URI must use application\/octet-stream/,
  );
  const source = fixture();
  const imageMismatch = JSON.parse(await source.gltf.text()) as Record<string, any>;
  const positionsBytes = new Uint8Array(
    source.expectedPositions.buffer,
    source.expectedPositions.byteOffset,
    source.expectedPositions.byteLength,
  );
  imageMismatch.buffers[0].uri = 'data:application/octet-stream;base64,' + Buffer.from(positionsBytes).toString('base64');
  imageMismatch.images[0].uri = 'data:image/png;base64,' + Buffer.from(source.imageBytes).toString('base64');
  imageMismatch.images[0].mimeType = 'image/jpeg';
  await assert.rejects(
    resolveLocalGltfFilesToGlb(new Blob([JSON.stringify(imageMismatch)]), source.resources),
    /mimeType must match its data URI MIME type/,
  );
  for (const malformedUri of [
    'data:application/octet-stream;base64,AA=A',
    'data:application/octet-stream;base64,AB==',
    'data:application/octet-stream,AAAA',
    'data:text/plain;base64,AAAA',
  ]) {
    await assert.rejects(resolveLocalGltfFilesToGlb(makeJson(malformedUri, 1), []), /data URI|base64/);
  }

  const output = await resolveLocalGltfFilesToGlb(makeJson(uri), []);
  await assert.rejects(
    resolveLocalGltfFilesToGlb(makeJson(uri), [], { maxTotalResourceBytes: output.byteLength - 1 }),
    /resolved GLB exceeds maxTotalResourceBytes/,
  );
});

test('aggregate inline and external resource caps reject before reading companion files', async () => {
  const inline = 'data:application/octet-stream;base64,' + Buffer.from([1, 2, 3, 4]).toString('base64');
  const companion = new Blob([new Uint8Array([5, 6, 7, 8])]);
  let reads = 0;
  Object.defineProperty(companion, 'arrayBuffer', {
    value: async () => {
      reads += 1;
      return new Uint8Array([5, 6, 7, 8]).buffer;
    },
  });
  const json = new Blob([JSON.stringify({
    asset: { version: '2.0' },
    buffers: [
      { uri: inline, byteLength: 4 },
      { uri: 'companion.bin', byteLength: 4 },
    ],
  })]);
  await assert.rejects(
    resolveLocalGltfFilesToGlb(json, [{ path: 'companion.bin', blob: companion }], {
      maxTotalResourceBytes: 7,
    }),
    /referenced local resources exceed maxTotalResourceBytes/,
  );
  assert.equal(reads, 0);
});
