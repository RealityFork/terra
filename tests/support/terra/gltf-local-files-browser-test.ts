import { parseTexturedSceneGltfFiles } from '../../../src/terra/gltf/gltf-local-files.ts';

const status = document.querySelector<HTMLElement>('#status');
const details = document.querySelector<HTMLElement>('#details');
if (!status || !details) throw new Error('Missing local glTF fixture output elements');

function report(message: string): void {
  details!.textContent += message + '\n';
}

function assert(condition: boolean, message: string): asserts condition {
  if (!condition) throw new Error(message);
}

function bytesEqual(actual: Uint8ClampedArray, expected: readonly number[], label: string): void {
  assert(actual.length === expected.length, label + ': pixel byte count mismatch');
  for (let i = 0; i < expected.length; i += 1) {
    if (Math.abs(actual[i]! - expected[i]!) > 1) {
      throw new Error(label + ': byte ' + i + ' expected ' + expected[i] + ', received ' + actual[i]);
    }
  }
}

async function canvasPng(): Promise<{ file: File; expected: readonly number[] }> {
  const expected = [
    255, 0, 0, 255, 0, 255, 0, 255,
    0, 0, 255, 255, 128, 128, 128, 255,
  ] as const;
  const canvas = document.createElement('canvas');
  canvas.width = 2;
  canvas.height = 2;
  const context = canvas.getContext('2d', { colorSpace: 'srgb', willReadFrequently: true });
  assert(context !== null, 'Could not create an sRGB source canvas');
  context.putImageData(new ImageData(new Uint8ClampedArray(expected), 2, 2, { colorSpace: 'srgb' }), 0, 0);
  const blob = await new Promise<Blob>((resolve, reject) => {
    canvas.toBlob((value) => value ? resolve(value) : reject(new Error('canvas.toBlob returned null')), 'image/png');
  });
  assert(blob.type === 'image/png', 'Canvas did not produce PNG bytes');
  return { file: new File([blob], 'pixels.png', { type: 'image/png' }), expected };
}

async function run(): Promise<void> {
  let scene: Awaited<ReturnType<typeof parseTexturedSceneGltfFiles>> | undefined;
  try {
    const positions = new Float32Array([-1, -1, 0, 1, -1, 0, 0, 1, 0]);
    const uv = new Float32Array([0, 0, 1, 0, 0.5, 1]);
    const positionsFile = new File([new Uint8Array(positions.buffer)], 'position.bin');
    const uvFile = new File([new Uint8Array(uv.buffer)], 'uv.bin');
    const { file: pngFile, expected } = await canvasPng();
    const json = {
      asset: { version: '2.0' },
      buffers: [
        { uri: 'position.bin', byteLength: positionsFile.size },
        { uri: 'uv.bin', byteLength: uvFile.size },
      ],
      bufferViews: [
        { buffer: 0, byteOffset: 0, byteLength: positionsFile.size, target: 34962 },
        { buffer: 1, byteOffset: 0, byteLength: uvFile.size, target: 34962 },
      ],
      accessors: [
        { bufferView: 0, componentType: 5126, count: 3, type: 'VEC3', min: [-1, -1, 0], max: [1, 1, 0] },
        { bufferView: 1, componentType: 5126, count: 3, type: 'VEC2' },
      ],
      images: [{ uri: 'pixels.png' }],
      textures: [{ source: 0 }, { source: 0 }],
      materials: [{ pbrMetallicRoughness: { baseColorTexture: { index: 0 } } }],
      meshes: [{ primitives: [{ attributes: { POSITION: 0, TEXCOORD_0: 1 }, material: 0 }] }],
      nodes: [{ mesh: 0 }],
      scenes: [{ nodes: [0] }],
      scene: 0,
    };
    const gltfFile = new File([JSON.stringify(json)], 'scene.gltf', { type: 'model/gltf+json' });
    scene = await parseTexturedSceneGltfFiles(gltfFile, [
      { path: 'models/position.bin', blob: positionsFile },
      { path: 'models/uv.bin', blob: uvFile },
      { path: 'models/pixels.png', blob: pngFile },
    ], { gltfPath: 'models/scene.gltf' });

    assert(scene.scene.meshInstances.length === 1, 'Expected one imported mesh instance');
    assert(scene.primitives.length === 1, 'Expected one imported primitive');
    assert(scene.primitives[0]!.positions.length === 9, 'Position accessor was not decoded');
    assert(scene.primitives[0]!.attributes.TEXCOORD_0?.count === 3, 'Second external buffer UVs were not decoded');
    assert(scene.textureImages.textures.length === 2, 'Expected two texture descriptors');
    const bitmap = scene.textureImages.textures[0]!.image;
    assert(bitmap === scene.textureImages.textures[1]!.image, 'Shared images[] source should share a decoded bitmap');
    assert(bitmap.width === 2 && bitmap.height === 2, 'Decoded external PNG dimensions differ from source');
    const readback = document.createElement('canvas');
    readback.width = 2;
    readback.height = 2;
    const readbackContext = readback.getContext('2d', { colorSpace: 'srgb', willReadFrequently: true });
    assert(readbackContext !== null, 'Could not create bitmap readback canvas');
    readbackContext.drawImage(bitmap, 0, 0);
    bytesEqual(readbackContext.getImageData(0, 0, 2, 2, { colorSpace: 'srgb' }).data, expected,
      'Decoded external PNG');

    report('PASS: selected scene and triangle imported from two explicit external buffer Files.');
    report('PASS: URI paths resolved relative to models/scene.gltf without network access.');
    report('PASS: external PNG decoded by createImageBitmap; shared texture source reused one ImageBitmap.');
    status!.dataset.result = 'pass';
    status!.textContent = 'PASS — local .gltf and external resources imported';
  } catch (error) {
    status!.dataset.result = 'fail';
    status!.textContent = 'FAIL — see details';
    report(error instanceof Error ? error.stack ?? error.message : String(error));
  } finally {
    scene?.dispose();
  }
}

void run();
