import { resolveGltfTextureImages } from '../../../src/terra/gltf/gltf-images.ts';
import { uploadImageBitmap } from '../../../src/terra/materials/texture.ts';

const statusElement = document.querySelector<HTMLElement>('#status');
const detailsElement = document.querySelector<HTMLElement>('#details');
if (!statusElement || !detailsElement) throw new Error('Missing browser test status elements');

function report(message: string): void {
  detailsElement!.textContent += `${message}\n`;
}

function assert(condition: boolean, message: string): asserts condition {
  if (!condition) throw new Error(message);
}

function assertPixelBytes(actual: Uint8ClampedArray, expected: readonly number[], label: string): void {
  assert(actual.length === expected.length, `${label}: expected ${expected.length} bytes, received ${actual.length}`);
  for (let i = 0; i < expected.length; i += 1) {
    if (Math.abs(actual[i] - expected[i]) > 1) {
      throw new Error(`${label}: byte ${i} expected ${expected[i]}, received ${actual[i]}`);
    }
  }
}

function canvasToBlob(canvas: HTMLCanvasElement): Promise<Blob> {
  return new Promise((resolve, reject) => {
    canvas.toBlob((blob) => {
      if (blob) resolve(blob);
      else reject(new Error('canvas.toBlob returned null'));
    }, 'image/png');
  });
}

async function run(): Promise<void> {
  let resolution: Awaited<ReturnType<typeof resolveGltfTextureImages>> | undefined;
  let upload: ReturnType<typeof uploadImageBitmap> | undefined;
  let device: GPUDevice | undefined;

  try {
    assert(navigator.gpu !== undefined, 'navigator.gpu is unavailable; open this page in a WebGPU-capable browser');
    const adapter = await navigator.gpu.requestAdapter();
    assert(adapter !== null, 'No WebGPU adapter is available');
    device = await adapter.requestDevice();

    const expected = [
      255, 0, 0, 255,       0, 255, 0, 255,
      0, 0, 255, 255,       128, 128, 128, 255,
    ] as const;
    const canvas = document.createElement('canvas');
    canvas.width = 2;
    canvas.height = 2;
    const context = canvas.getContext('2d', { colorSpace: 'srgb', willReadFrequently: true });
    assert(context !== null, 'Could not create an sRGB canvas context');
    context.putImageData(new ImageData(new Uint8ClampedArray(expected), 2, 2, { colorSpace: 'srgb' }), 0, 0);
    assertPixelBytes(
      context.getImageData(0, 0, 2, 2, { colorSpace: 'srgb' }).data,
      expected,
      'Canvas source pixels',
    );

    const pngBlob = await canvasToBlob(canvas);
    assert(pngBlob.type === 'image/png', `Expected image/png Blob, got ${pngBlob.type}`);
    const pngBytes = new Uint8Array(await pngBlob.arrayBuffer());
    const resolvedBuffers = [pngBytes];
    const gltfLikeDocument = {
      buffers: [{ byteLength: pngBytes.byteLength }],
      bufferViews: [{ buffer: 0, byteOffset: 0, byteLength: pngBytes.byteLength }],
      images: [{ bufferView: 0, mimeType: 'image/png' }],
      samplers: [],
      textures: [{ source: 0 }, { source: 0 }],
    };

    resolution = await resolveGltfTextureImages(gltfLikeDocument, resolvedBuffers);
    assert(resolution.images.size === 1, `Expected one unique decoded image, received ${resolution.images.size}`);
    assert(resolution.textures.length === 2, `Expected two texture links, received ${resolution.textures.length}`);
    assert(
      resolution.textures[0].image === resolution.textures[1].image,
      'Textures that reference one images[] item must share one ImageBitmap',
    );
    const bitmap = resolution.textures[0].image;
    assert(bitmap.width === 2 && bitmap.height === 2, `Expected a 2x2 bitmap, got ${bitmap.width}x${bitmap.height}`);

    const readbackCanvas = document.createElement('canvas');
    readbackCanvas.width = bitmap.width;
    readbackCanvas.height = bitmap.height;
    const readbackContext = readbackCanvas.getContext('2d', {
      colorSpace: 'srgb',
      willReadFrequently: true,
    });
    assert(readbackContext !== null, 'Could not create ImageBitmap readback canvas context');
    readbackContext.drawImage(bitmap, 0, 0);
    assertPixelBytes(
      readbackContext.getImageData(0, 0, 2, 2, { colorSpace: 'srgb' }).data,
      expected,
      'Decoded ImageBitmap pixels',
    );
    report('PASS: real createImageBitmap decoded the PNG into the expected 2x2 sRGB pixels.');
    report('PASS: two textures share the single ImageBitmap resolved from images[0].');

    let closeCalls = 0;
    const originalClose = bitmap.close.bind(bitmap);
    Object.defineProperty(bitmap, 'close', {
      configurable: true,
      value: () => {
        closeCalls += 1;
        originalClose();
      },
    });

    device.pushErrorScope('validation');
    let uploadFailure: unknown;
    try {
      upload = uploadImageBitmap(device, bitmap, { colorSpace: 'srgb' });
    } catch (error) {
      uploadFailure = error;
    }
    const validationError = await device.popErrorScope();
    assert(uploadFailure === undefined, `uploadImageBitmap threw: ${String(uploadFailure)}`);
    assert(validationError === null, `WebGPU validation error during upload: ${validationError?.message ?? 'unknown error'}`);
    report('PASS: ImageBitmap uploaded to a real WebGPU texture with no validation error.');

    resolution.dispose();
    resolution.dispose();
    assert(closeCalls === 1, `Expected dispose to close the shared bitmap once, received ${closeCalls} close calls`);
    report('PASS: dispose closed the shared ImageBitmap exactly once and is idempotent.');

    statusElement!.dataset.result = 'pass';
    statusElement!.textContent = 'PASS — all image and WebGPU checks passed';
  } catch (error) {
    statusElement!.dataset.result = 'fail';
    statusElement!.textContent = 'FAIL — see details';
    report(error instanceof Error ? error.stack ?? error.message : String(error));
  } finally {
    upload?.destroy();
    resolution?.dispose();
    device?.destroy();
  }
}

void run();
