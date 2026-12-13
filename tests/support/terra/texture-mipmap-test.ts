import { uploadImageBitmap, uploadImageBitmapWithMipmaps, type TerraTexture } from '../../../src/terra/materials/texture.ts';

const statusElement = document.querySelector<HTMLPreElement>('#status');
const sourceCanvasElement = document.querySelector<HTMLCanvasElement>('#source');
if (!statusElement || !sourceCanvasElement) throw new Error('Mipmap test page is missing its DOM elements.');
const sourceCanvas: HTMLCanvasElement = sourceCanvasElement;
const status = statusElement;
function report(state: 'pass' | 'fail', message: string): void {
  status.dataset.state = state;
  status.textContent = message;
}
function makeSourcePixels(): ImageData {
  const pixels = new Uint8ClampedArray(5 * 3 * 4);
  const redColumns = [128, 0, 128, 0, 128];
  const greenColumns = [255, 0, 255, 0, 255];
  for (let y = 0; y < 3; y += 1) {
    for (let x = 0; x < 5; x += 1) {
      const offset = (y * 5 + x) * 4;
      pixels[offset] = redColumns[x]!;
      pixels[offset + 1] = greenColumns[x]!;
      pixels[offset + 2] = 64;
      pixels[offset + 3] = 255;
    }
  }
  return new ImageData(pixels, 5, 3);
}
function sourceShader(lod: number, sampleU = 0.5, implicitDerivatives = false): string {
  const fragmentSignature = implicitDerivatives
    ? '@fragment fn fragmentMain(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {'
    : '@fragment fn fragmentMain() -> @location(0) vec4<f32> {';
  const uvExpression = implicitDerivatives
    ? 'vec2<f32>(' + sampleU + ' + (position.x - 0.5) * 1.0, 0.5)'
    : 'vec2<f32>(' + sampleU + ',0.5)';
  const sampleExpression = implicitDerivatives
    ? 'textureSample(sourceTexture, sourceSampler, ' + uvExpression + ')'
    : 'textureSampleLevel(sourceTexture, sourceSampler, ' + uvExpression + ', ' + lod + ')';
  return [
    '@group(0) @binding(0) var sourceTexture: texture_2d<f32>;',
    '@group(0) @binding(1) var sourceSampler: sampler;',
    '@vertex fn vertexMain(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {',
    '  var p = array<vec2<f32>, 3>(vec2<f32>(-1.0,-1.0), vec2<f32>(3.0,-1.0), vec2<f32>(-1.0,3.0));',
    '  return vec4<f32>(p[i],0.0,1.0);',
    '}',
    fragmentSignature,
    '  return ' + sampleExpression + ';',
    '}',
  ].join('\n');
}

async function run(): Promise<void> {
  if (!navigator.gpu) throw new Error('WebGPU is unavailable in this browser.');
  const context = sourceCanvas.getContext('2d');
  if (!context) throw new Error('A 2D canvas context is unavailable.');
  context.putImageData(makeSourcePixels(), 0, 0);
  const bitmap = await createImageBitmap(sourceCanvas);
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) {
    bitmap.close();
    throw new Error('WebGPU adapter is unavailable.');
  }
  const device = await adapter.requestDevice();
  const resources: Array<GPUTexture | GPUBuffer> = [];
  let srgb: TerraTexture | undefined;
  let linear: TerraTexture | undefined;
  const additionalTextures: TerraTexture[] = [];
  device.addEventListener('uncapturederror', (event) => {
    report('fail', 'Uncaptured GPU error: ' + (event as GPUUncapturedErrorEvent).error.message);
  });
  device.pushErrorScope('validation');
  try {
    const trackTexture = (upload: Promise<TerraTexture>): Promise<TerraTexture> =>
      upload.then((texture) => {
        additionalTextures.push(texture);
        return texture;
      });
    const [srgbMip, linearMip, nearestMip, nearestBaseMip, linearBaseMip] = await Promise.all([
      trackTexture(uploadImageBitmapWithMipmaps(device, bitmap, {
        colorSpace: 'srgb',
        sampler: { minFilter: 9987, magFilter: 9729 },
      })),
      trackTexture(uploadImageBitmapWithMipmaps(device, bitmap, {
        colorSpace: 'linear',
        sampler: { minFilter: 9987, magFilter: 9729 },
      })),
      trackTexture(uploadImageBitmapWithMipmaps(device, bitmap, {
        colorSpace: 'srgb',
        sampler: { minFilter: 9984, magFilter: 9729 },
      })),
      trackTexture(uploadImageBitmapWithMipmaps(device, bitmap, {
        colorSpace: 'srgb',
        sampler: { minFilter: 9728, magFilter: 9729 },
      })),
      trackTexture(uploadImageBitmapWithMipmaps(device, bitmap, {
        colorSpace: 'srgb',
        sampler: { minFilter: 9729, magFilter: 9728 },
      })),
    ]);
    srgb = srgbMip;
    linear = linearMip;
    const nearestSync = uploadImageBitmap(device, bitmap, {
      colorSpace: 'srgb',
      sampler: { minFilter: 9728, magFilter: 9729 },
    });
    const linearSync = uploadImageBitmap(device, bitmap, {
      colorSpace: 'srgb',
      sampler: { minFilter: 9729, magFilter: 9728 },
    });
    additionalTextures.push(nearestSync, linearSync);
    bitmap.close();
    if (srgb.mipLevelCount !== 3 || linear.mipLevelCount !== 3) {
      throw new Error('5×3 image should produce mip dimensions 5×3 → 2×1 → 1×1.');
    }

    const shader = device.createShaderModule({ label: 'mipmap sample readback shader', code: sourceShader(2) });
    const compilation = await shader.getCompilationInfo();
    const shaderErrors = compilation.messages.filter((message) => message.type === 'error');
    if (shaderErrors.length > 0) {
      throw new Error('Readback WGSL compilation failed: ' + shaderErrors.map((item) => item.message).join(' | '));
    }
    const bindGroupLayout = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '2d' } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
      ],
    });
    const pipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [bindGroupLayout] });
    const pipelineFor = (
      format: GPUTextureFormat,
      lod: number,
      sampleU: number,
      implicitDerivatives = false,
    ): GPURenderPipeline => {
      const lodShader = lod === 2 && sampleU === 0.5 && !implicitDerivatives ? shader : device.createShaderModule({
        label: 'mipmap sample readback shader LOD ' + lod,
        code: sourceShader(lod, sampleU, implicitDerivatives),
      });
      return device.createRenderPipeline({
        layout: pipelineLayout,
        vertex: { module: lodShader, entryPoint: 'vertexMain' },
        fragment: { module: lodShader, entryPoint: 'fragmentMain', targets: [{ format }] },
        primitive: { topology: 'triangle-list', cullMode: 'none' },
      });
    };

    async function renderMip(
      texture: TerraTexture,
      sampler: GPUSampler,
      targetFormat: GPUTextureFormat,
      label: string,
      lod: number,
      sampleU = 0.5,
      viewMipLevelCount = 3,
      implicitDerivatives = false,
      defaultView?: GPUTextureView,
    ): Promise<number[]> {
      const pipeline = pipelineFor(targetFormat, lod, sampleU, implicitDerivatives);
      const bindGroup = device.createBindGroup({
        layout: bindGroupLayout,
        entries: [
          { binding: 0, resource: defaultView ?? texture.texture.createView({ baseMipLevel: 0, mipLevelCount: viewMipLevelCount }) },
          { binding: 1, resource: sampler },
        ],
      });
      const target = device.createTexture({
        label: label + ' readback target',
        size: { width: 1, height: 1, depthOrArrayLayers: 1 },
        format: targetFormat,
        usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
      });
      const readback = device.createBuffer({
        label: label + ' pixel buffer',
        size: 256,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      });
      resources.push(target, readback);
      const encoder = device.createCommandEncoder({ label: label + ' mip sampling' });
      const pass = encoder.beginRenderPass({
        colorAttachments: [{
          view: target.createView(),
          loadOp: 'clear',
          storeOp: 'store',
          clearValue: { r: 0, g: 0, b: 0, a: 0 },
        }],
      });
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bindGroup);
      pass.draw(3);
      pass.end();
      encoder.copyTextureToBuffer(
        { texture: target },
        { buffer: readback, bytesPerRow: 256, rowsPerImage: 1 },
        { width: 1, height: 1, depthOrArrayLayers: 1 },
      );
      device.queue.submit([encoder.finish()]);
      await device.queue.onSubmittedWorkDone();
      await readback.mapAsync(GPUMapMode.READ);
      const result = Array.from(new Uint8Array(readback.getMappedRange()).subarray(0, 4));
      readback.unmap();
      return result;
    }

    const srgbLinearReadback = await renderMip(srgb, srgb.sampler, 'rgba8unorm', 'sRGB source sampled as linear', 2, 0.5, 3, false, srgb.view);
    const linearReadback = await renderMip(linear, linear.sampler, 'rgba8unorm', 'linear source sampled raw', 2, 0.5, 3, false, linear.view);
    const srgbEncodedReadback = await renderMip(srgb, srgb.sampler, 'rgba8unorm-srgb', 'sRGB encoded render-target readback', 2, 0.5, 3, false, srgb.view);
    const baseNearestReadback = await renderMip(nearestBaseMip, nearestBaseMip.sampler, 'rgba8unorm', '9728 API base view', 2, 0.5, 1, false, nearestBaseMip.view);
    const baseLinearReadback = await renderMip(linearBaseMip, linearBaseMip.sampler, 'rgba8unorm', '9729 API base view', 2, 0.5, 1, false, linearBaseMip.view);
    const mipNearestReadback = await renderMip(nearestMip, nearestMip.sampler, 'rgba8unorm', '9984 API mip view', 2, 0.5, 3, false, nearestMip.view);
    const explicitSingleLevelNearestMin = await renderMip(
      nearestBaseMip, nearestBaseMip.sampler, 'rgba8unorm', 'async API explicit LOD / nearest min', 2, 0.44, 1, false, nearestBaseMip.view,
    );
    const explicitSingleLevelLinearMin = await renderMip(
      linearBaseMip, linearBaseMip.sampler, 'rgba8unorm', 'async API explicit LOD / linear min', 2, 0.44, 1, false, linearBaseMip.view,
    );
    const implicitSingleLevelNearestMin = await renderMip(
      nearestBaseMip, nearestBaseMip.sampler, 'rgba8unorm', 'async API implicit derivatives / nearest min', 2, 0.44, 1, true, nearestBaseMip.view,
    );
    const implicitSingleLevelLinearMin = await renderMip(
      linearBaseMip, linearBaseMip.sampler, 'rgba8unorm', 'async API implicit derivatives / linear min', 2, 0.44, 1, true, linearBaseMip.view,
    );
    const syncSingleLevelNearestMin = await renderMip(
      nearestSync, nearestSync.sampler, 'rgba8unorm', 'sync API implicit derivatives / nearest min', 2, 0.44, 1, true, nearestSync.view,
    );
    const syncSingleLevelLinearMin = await renderMip(
      linearSync, linearSync.sampler, 'rgba8unorm', 'sync API implicit derivatives / linear min', 2, 0.44, 1, true, linearSync.view,
    );
    const srgbRed = srgbLinearReadback[0]!;
    const linearRed = linearReadback[0]!;
    const srgbGreenEncoded = srgbEncodedReadback[1]!;
    const explicitSingleViewUsesMin =
      Math.abs(explicitSingleLevelNearestMin[0]! - 55) <= 3 &&
      Math.abs(explicitSingleLevelLinearMin[0]! - 38) <= 3;
    const implicitSingleViewUsesMin =
      Math.abs(implicitSingleLevelNearestMin[0]! - 55) <= 3 &&
      Math.abs(implicitSingleLevelLinearMin[0]! - 38) <= 3;
    const syncSingleViewUsesMin =
      Math.abs(syncSingleLevelNearestMin[0]! - 55) <= 3 &&
      Math.abs(syncSingleLevelLinearMin[0]! - 38) <= 3;
    if (srgbRed < 30 || srgbRed > 37 || linearRed < 72 || linearRed > 82 ||
        Math.abs(srgbLinearReadback[1]! - 153) > 3 || Math.abs(srgbGreenEncoded - 203) > 3 ||
        Math.abs(baseNearestReadback[0]! - 55) > 3 || Math.abs(baseLinearReadback[0]! - 55) > 3 ||
        Math.abs(baseNearestReadback[1]! - 255) > 3 || Math.abs(baseLinearReadback[1]! - 255) > 3 ||
        Math.abs(mipNearestReadback[0]! - srgbRed) > 3 || baseNearestReadback[0]! <= mipNearestReadback[0]! + 15 ||
        baseLinearReadback[0]! <= mipNearestReadback[0]! + 15 ||
        !explicitSingleViewUsesMin ||
        !implicitSingleViewUsesMin ||
        !syncSingleViewUsesMin) {
      throw new Error(
        'Unexpected sampler/mipmap samples. Expected sRGB LOD2 R≈33, linear LOD2 R≈77, linear G≈153, sRGB-target G≈203, base-clamped 9728/9729 RG≈[55,255], and 9984 mip R≈33; got sRGB-linear=[' +
        srgbLinearReadback + '], linear=[' + linearReadback + '], sRGB-target=[' + srgbEncodedReadback + '], async 9728=[' + baseNearestReadback + '], async 9729=[' + baseLinearReadback + '], 9984=[' + mipNearestReadback + '], explicit base-only=[' + explicitSingleLevelNearestMin + '/' + explicitSingleLevelLinearMin + '], implicit async=[' + implicitSingleLevelNearestMin + '/' + implicitSingleLevelLinearMin + '], implicit sync=[' + syncSingleLevelNearestMin + '/' + syncSingleLevelLinearMin + '].',
      );
    }
    const validationError = await device.popErrorScope();
    if (validationError) throw new Error('WebGPU validation error: ' + validationError.message);
    report('pass',
      'PASS — full 5×3 → 2×1 → 1×1 GPU mip chain, no WebGPU validation errors.\\n' +
      'Same ImageBitmap uploaded once as sRGB and once as linear.\\n' +
      'sRGB source sampled to linear target RGBA: [' + srgbLinearReadback + '] (R≈33).\\n' +
      'Linear source sampled to linear target RGBA: [' + linearReadback + '] (R≈77).\\n' +
      'sRGB source sampled to sRGB target RGBA: [' + srgbEncodedReadback + '] (G≈203).\\n' +
      'Explicit LOD 2, actual 9984 texture.view + sampler selects coarse 1×1 mip: [' + mipNearestReadback + '] (R≈33).\\n' +
      'Async mip uploader, actual base-only view + 9728/9729 samplers at u=0.44: [' + explicitSingleLevelNearestMin + '] / [' + explicitSingleLevelLinearMin + ']; minFilter retained: ' + explicitSingleViewUsesMin + '.\\n' +
      'Implicit derivatives, async base-only view at u=0.44: [' + implicitSingleLevelNearestMin + '] / [' + implicitSingleLevelLinearMin + ']; minFilter retained: ' + implicitSingleViewUsesMin + '.\\n' +
      'Implicit derivatives, sync uploadImageBitmap base-only views at u=0.44: [' + syncSingleLevelNearestMin + '] / [' + syncSingleLevelLinearMin + ']; minFilter retained: ' + syncSingleViewUsesMin + '.\\n' +
      'Five asynchronous mip uploads ran concurrently on the same device; synchronous uploads were sampled separately.'
    );
    for (const texture of additionalTextures) texture.destroy();
    for (const resource of resources) resource.destroy();
    device.destroy();
  } catch (error) {
    const validationError = await device.popErrorScope();
    bitmap.close();
    for (const texture of additionalTextures) {
      try { texture.destroy(); } catch {}
    }
    for (const resource of resources) {
      try { resource.destroy(); } catch {}
    }
    device.destroy();
    throw new Error((error instanceof Error ? error.message : String(error)) +
      (validationError ? ' (validation: ' + validationError.message + ')' : ''));
  }
}

void run().catch((error: unknown) => report('fail', 'FAIL — ' + (error instanceof Error ? error.message : String(error))));
