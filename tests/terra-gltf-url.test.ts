import assert from 'node:assert/strict';
import test from 'node:test';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import { parseStaticSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';
import { loadGltfUrlToGlb } from '../src/terra/gltf/gltf-url.ts';

const positions = new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]);
const geometry = {
  asset: { version: '2.0' },
  bufferViews: [{ buffer: 0, byteLength: positions.byteLength }],
  accessors: [{ bufferView: 0, componentType: 5126, type: 'VEC3', count: 3, min: [0, 0, 0], max: [1, 1, 0] }],
  meshes: [{ primitives: [{ attributes: { POSITION: 0 } }] }],
  nodes: [{ mesh: 0 }],
  scenes: [{ nodes: [0] }],
  scene: 0,
};

test('URL glTF resolves escaped relative buffers and images against the redirected model URL', async () => {
  const calls: string[] = [];
  const image = new Uint8Array([1, 2, 3, 4]);
  const result = await loadGltfUrlToGlb('scene.gltf', {
    baseUrl: 'https://example.test/old/',
    fetch: async input => {
      const url = String(input);
      calls.push(url);
      if (url.endsWith('/scene.gltf')) {
        const response = Response.json({
          ...geometry,
          buffers: [{ uri: '../bin/mesh%20data.bin?v=2', byteLength: positions.byteLength }],
          images: [{ uri: '../images/albedo.png?v=1#fragment' }],
        });
        Object.defineProperty(response, 'url', { value: 'https://example.test/shared/models/scene.gltf' });
        return response;
      }
      if (url.endsWith('/mesh%20data.bin?v=2')) return new Response(positions.buffer);
      if (url.endsWith('/albedo.png?v=1')) return new Response(image);
      return new Response(null, { status: 404 });
    },
  });
  assert.deepEqual(calls, [
    'https://example.test/old/scene.gltf',
    'https://example.test/shared/bin/mesh%20data.bin?v=2',
    'https://example.test/shared/images/albedo.png?v=1',
  ]);
  const { json, bin } = parseGLB(result);
  assert.deepEqual(json.images, [{ bufferView: 1, mimeType: 'image/png' }]);
  assert.deepEqual(bin?.subarray(positions.byteLength), image);
  assert.deepEqual(parseStaticSceneGLB(result).primitives[0]?.positions, positions);
});

function binaryGlb(document: Record<string, unknown>): Uint8Array<ArrayBuffer> {
  const json = new TextEncoder().encode(JSON.stringify(document));
  const jsonLength = Math.ceil(json.byteLength / 4) * 4;
  const binHeader = 20 + jsonLength;
  const binStart = binHeader + 8;
  const bytes = new Uint8Array(binStart + positions.byteLength);
  const writer = new DataView(bytes.buffer);
  const header = [0x46546c67, 2, bytes.byteLength, jsonLength, 0x4e4f534a];
  header.forEach((value, i) => writer.setUint32(i * 4, value, true));
  bytes.fill(0x20, 20, binHeader);
  bytes.set(json, 20);
  writer.setUint32(binHeader, positions.byteLength, true);
  writer.setUint32(binHeader + 4, 0x004e4942, true);
  bytes.set(new Uint8Array(positions.buffer), binStart);
  return bytes;
}

test('URL GLB preserves embedded geometry and resolves an external image', async () => {
  const document = { ...geometry, buffers: [{ byteLength: positions.byteLength }] };
  const selfContained = binaryGlb(document);
  assert.deepEqual(await loadGltfUrlToGlb('https://example.test/model.glb', {
    fetch: async () => new Response(selfContained),
  }), selfContained);

  const source = binaryGlb({ ...document, images: [{ uri: 'textures/paint' }] });
  const result = await loadGltfUrlToGlb('https://example.test/model.glb', {
    fetch: async input => {
      if (String(input) === 'https://example.test/model.glb') return new Response(source);
      assert.equal(String(input), 'https://example.test/textures/paint');
      return new Response(new Uint8Array([5, 6, 7, 8]), { headers: { 'content-type': 'image/jpeg' } });
    },
  });
  assert.deepEqual(parseGLB(result).json.images, [{ bufferView: 1, mimeType: 'image/jpeg' }]);
  assert.deepEqual(parseStaticSceneGLB(result).primitives[0]?.positions, positions);
});

test('URL GLB resolves a BasisU image from the response MIME type', async () => {
  const bytes = new Uint8Array([0xab, 0x4b, 0x54, 0x58, 0x20, 0x32, 0x30, 0xbb, 0x0d, 0x0a, 0x1a, 0x0a]);
  const textures = [{ extensions: { KHR_texture_basisu: { source: 0 } } }];
  const source = binaryGlb({
    ...geometry,
    buffers: [{ byteLength: positions.byteLength }],
    extensionsUsed: ['KHR_texture_basisu'],
    extensionsRequired: ['KHR_texture_basisu'],
    images: [{ uri: 'images/color' }],
    textures,
  });
  const result = await loadGltfUrlToGlb('https://example.test/model.glb', {
    fetch: async input => {
      if (String(input) === 'https://example.test/model.glb') return new Response(source);
      assert.equal(String(input), 'https://example.test/images/color');
      return new Response(bytes, { headers: { 'content-type': 'image/ktx2; charset=binary' } });
    },
  });
  const { json, bin } = parseGLB(result);
  assert.deepEqual(json.images, [{ bufferView: 1, mimeType: 'image/ktx2' }]);
  assert.deepEqual(json.textures, textures);
  assert.deepEqual(json.extensionsRequired, ['KHR_texture_basisu']);
  assert.deepEqual(bin?.subarray(positions.byteLength), bytes);
});

test('URL loader cancels a streamed companion when it crosses the limit', async () => {
  let cancelled = false;
  await assert.rejects(loadGltfUrlToGlb('https://example.test/model.gltf', {
    maxResourceFileBytes: 4,
    fetch: async input => {
      if (String(input).endsWith('.gltf')) {
        return Response.json({ asset: { version: '2.0' }, buffers: [{ uri: 'large.bin', byteLength: 2 }] });
      }
      const stream = new ReadableStream<Uint8Array>({
        start(controller) { controller.enqueue(new Uint8Array(8)); },
        cancel() { cancelled = true; },
      });
      return new Response(stream);
    },
  }), /large\.bin exceeds its byte limit of 4/);
  assert.equal(cancelled, true);
});
