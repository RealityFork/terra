import { mat4 } from '../src/math.ts';
import { prepareAttributeAwareLods } from '../src/terra/geometry/attribute-aware-lod-preparation.ts';
import { adaptStaticPrimitiveForAttributeAwareLod } from '../src/terra/gltf/gltf-attribute-aware-lod-adapter.ts';
import { parseAnimatedSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';
import { VIEWER_LOD_VERTEX_ATTRIBUTE_LAYOUT, repackAttributeAwareLodSetForViewer } from '../src/terra/viewer/geometry/viewer-attribute-aware-lod-repack.ts';
import { ViewerAttributeAwareLodSceneCache } from '../src/terra/viewer/geometry/viewer-attribute-aware-lod-scene-cache.ts';
import { createViewerAttributeAwareLodFixtureGlb } from './support/terra/fixtures/viewer-attribute-aware-lod-fixture.ts';

const SHADER = `
struct Transform { mvp: mat4x4<f32> }
@group(0) @binding(0) var<uniform> transform: Transform;

struct Varying {
  @builtin(position) position: vec4<f32>,
  @location(0) normal: vec3<f32>,
  @location(1) uv: vec2<f32>,
  @location(2) color: vec4<f32>,
}

@vertex
fn vertexMain(
  @location(0) position: vec3<f32>,
  @location(1) normal: vec3<f32>,
  @location(2) uv: vec2<f32>,
  @location(3) tangent: vec4<f32>,
  @location(4) color: vec4<f32>,
) -> Varying {
  var output: Varying;
  output.position = transform.mvp * vec4<f32>(position, 1.0);
  output.normal = normal + tangent.xyz * 0.0;
  output.uv = uv;
  output.color = color;
  return output;
}

@fragment
fn fragmentMain(input: Varying) -> @location(0) vec4<f32> {
  let n = normalize(input.normal);
  let light = 0.25 + 0.75 * max(dot(n, normalize(vec3<f32>(-0.3, 0.5, 1.0))), 0.0);
  let pattern = 0.92 + 0.08 * abs(sin(input.uv.x * 20.0) * cos(input.uv.y * 20.0));
  return vec4<f32>(input.color.rgb * light * pattern, 1.0);
}
`;

function assert(condition: unknown, message: string): asserts condition {
  if (!condition) throw new Error(message);
}

export async function runViewerLodSceneCacheGpuFixture(
  device: GPUDevice,
  context: GPUCanvasContext,
  canvas: HTMLCanvasElement,
  result: HTMLElement,
): Promise<() => void> {
  let cache: ViewerAttributeAwareLodSceneCache | undefined;
  let exactCache: ViewerAttributeAwareLodSceneCache | undefined;
  let deniedCache: ViewerAttributeAwareLodSceneCache | undefined;
  let leaseA: Awaited<ReturnType<ViewerAttributeAwareLodSceneCache['acquire']>> | undefined;
  let leaseB: Awaited<ReturnType<ViewerAttributeAwareLodSceneCache['acquire']>> | undefined;
  let exactLease: Awaited<ReturnType<ViewerAttributeAwareLodSceneCache['acquire']>> | undefined;
  let reacquired: Awaited<ReturnType<ViewerAttributeAwareLodSceneCache['acquire']>> | undefined;
  const transientBuffers: GPUBuffer[] = [];
  let configured = false;
  let disposed = false;
  try {
    const parsed = parseAnimatedSceneGLB(createViewerAttributeAwareLodFixtureGlb());
    assert(parsed.animations.length === 0 && parsed.primitives.length === 1 &&
      parsed.scene.meshInstances.length === 2, 'Expected the shared static two-node GLB fixture.');
    const primitive = parsed.primitives[0]!;
    const input = adaptStaticPrimitiveForAttributeAwareLod(primitive);
    const prepared = prepareAttributeAwareLods(input, { targetTriangleCounts: [180, 120, 60] });
    const repacked = repackAttributeAwareLodSetForViewer(prepared);
    assert(repacked.length > 1, 'Fixture did not produce a reduced level.');
    const totalBytes = repacked.reduce((sum, level) => sum + level.vertices.byteLength + level.indices.byteLength, 0);
    assert(totalBytes > 0 && totalBytes < 16 * 1024 * 1024, 'Fixture size is outside the per-primitive test cap.');

    exactCache = new ViewerAttributeAwareLodSceneCache(device, { maxTotalBytes: totalBytes });
    [leaseA, leaseB] = await Promise.all([exactCache.acquire(repacked), exactCache.acquire(repacked)]);
    assert(leaseA.byteSize === totalBytes, 'Cache byte accounting does not match packed buffers.');
    assert(exactCache.stats.residentBytes === totalBytes && exactCache.stats.reservedBytes === 0,
      'Exact-total-budget acquire did not commit the full expected budget.');
    assert(leaseA.levels.length === repacked.length, 'Cache returned the wrong level count.');
    for (let index = 0; index < repacked.length; index += 1) {
      assert(leaseA.levels[index]!.vertexBuffer === leaseB.levels[index]!.vertexBuffer &&
        leaseA.levels[index]!.indexBuffer === leaseB.levels[index]!.indexBuffer,
      'Concurrent same-array acquire did not reuse the uploaded buffers.');
      assert(leaseA.levels[index]!.indexCount === repacked[index]!.indexCount &&
        leaseA.levels[index]!.triangleCount === repacked[index]!.triangleCount,
      'Cache level metadata differs from the repacked source.');
    }

    deniedCache = new ViewerAttributeAwareLodSceneCache(device, { maxTotalBytes: totalBytes - 1 });
    let budgetRejected = false;
    try { await deniedCache.acquire(repacked); }
    catch (error) { budgetRejected = error instanceof Error && /total scene cache budget/.test(error.message); }
    assert(budgetRejected, 'Cache accepted a set one byte above its total scene budget.');
    assert(deniedCache.stats.usedBytes === 0 && deniedCache.stats.pendingPrimitiveCount === 0,
      'Rejected budget request retained or reserved bytes.');

    const originalSourceVertexBuffer = leaseB.levels[0]!.vertexBuffer;
    const sourceTriangleCount = leaseB.levels[0]!.triangleCount;
    const reducedTriangleCount = leaseB.levels[1]!.triangleCount;
    leaseA.release();
    assert(exactCache.stats.residentBytes === totalBytes &&
      leaseB.levels[0]!.vertexBuffer === originalSourceVertexBuffer,
    'Releasing one shared handle destroyed the other handle’s resident buffers.');

    const format = navigator.gpu.getPreferredCanvasFormat();
    context.configure({ device, format, alphaMode: 'opaque' });
    configured = true;
    const shader = device.createShaderModule({ label: 'LOD scene cache fixture shader', code: SHADER });
    const compilation = await shader.getCompilationInfo();
    assert(!compilation.messages.some((message) => message.type === 'error'),
      'Fixture shader compilation failed.');
    device.pushErrorScope('validation');
    const pipeline = device.createRenderPipeline({
      label: 'Fixed 64-byte viewer layout scene cache fixture',
      layout: 'auto',
      vertex: {
        module: shader,
        entryPoint: 'vertexMain',
        buffers: [{
          arrayStride: 64,
          attributes: VIEWER_LOD_VERTEX_ATTRIBUTE_LAYOUT.map((attribute) => ({
            shaderLocation: attribute.shaderLocation,
            offset: attribute.offset,
            format: attribute.format as GPUVertexFormat,
          })),
        }],
      },
      fragment: { module: shader, entryPoint: 'fragmentMain', targets: [{ format }] },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
    });
    const pipelineError = await device.popErrorScope();
    assert(!pipelineError, 'Viewer-layout pipeline validation failed: ' + (pipelineError?.message ?? ''));

    const projection = mat4.perspectiveZO(mat4.create(), Math.PI / 3, canvas.width / 2 / canvas.height, 0.1, 100);
    const bindGroupLayout = pipeline.getBindGroupLayout(0);
    const instances = [
      { label: 'source (near)', instance: parsed.scene.meshInstances[0]!, levelIndex: 0, viewport: 0 },
      { label: 'reduced (far)', instance: parsed.scene.meshInstances[1]!, levelIndex: 1, viewport: 1 },
    ];
    const bindGroups: GPUBindGroup[] = [];
    for (const item of instances) {
      const mvp = mat4.multiply(mat4.create(), projection, item.instance.node.worldMatrix);
      const uniformBuffer = device.createBuffer({
        label: item.label + ' viewer-layout transform',
        size: 64,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });
      transientBuffers.push(uniformBuffer);
      device.queue.writeBuffer(uniformBuffer, 0, new Float32Array(mvp));
      bindGroups.push(device.createBindGroup({
        layout: bindGroupLayout,
        entries: [{ binding: 0, resource: { buffer: uniformBuffer } }],
      }));
    }

    device.pushErrorScope('validation');
    const encoder = device.createCommandEncoder({ label: 'Cached LOD indexed draws' });
    const pass = encoder.beginRenderPass({
      colorAttachments: [{
        view: context.getCurrentTexture().createView(),
        clearValue: { r: 0.035, g: 0.055, b: 0.075, a: 1 },
        loadOp: 'clear',
        storeOp: 'store',
      }],
    });
    pass.setPipeline(pipeline);
    for (let index = 0; index < instances.length; index += 1) {
      const item = instances[index]!;
      const level = leaseB.levels[item.levelIndex]!;
      pass.setViewport(index * (canvas.width / 2), 0, canvas.width / 2, canvas.height, 0, 1);
      pass.setBindGroup(0, bindGroups[index]!);
      pass.setVertexBuffer(0, level.vertexBuffer);
      pass.setIndexBuffer(level.indexBuffer, 'uint32');
      pass.drawIndexed(level.indexCount);
    }
    pass.end();
    device.queue.submit([encoder.finish()]);
    const drawError = await device.popErrorScope();
    assert(!drawError, 'Cached indexed draw validation failed: ' + (drawError?.message ?? ''));

    leaseB.release();
    leaseB = undefined;
    assert(exactCache.stats.usedBytes === 0, 'Last release did not free resident budget.');
    exactCache.dispose();
    exactCache = undefined;

    cache = new ViewerAttributeAwareLodSceneCache(device, { maxTotalBytes: totalBytes });
    reacquired = await cache.acquire(repacked);
    assert(reacquired.levels[0]!.vertexBuffer !== originalSourceVertexBuffer,
      'Last-release reacquire reused a destroyed GPU buffer.');
    assert(cache.stats.usedBytes === totalBytes, 'Reacquire did not reserve and commit scene bytes.');
    result.dataset.state = 'pass';
    result.textContent = [
      'PASS: scene-owned viewer LOD cache buffers uploaded and indexed draws validated',
      'Imported GLB: one shared mesh, two node instances; packed vertex stride: 64 bytes.',
      'Acquire twice: same vertex/index buffers; releasing one handle kept the shared entry alive.',
      'Exact budget accepted: ' + totalBytes + ' bytes; one-byte-under budget rejected with 0 retained bytes.',
      'Indexed draws: source ' + sourceTriangleCount + ' triangles; reduced ' + reducedTriangleCount + ' triangles.',
      'Release last → resident bytes 0 → reacquire created fresh buffers.',
      'Fixture shader is minimal; it does not exercise live viewer PBR, shadows, SSAO, picking, or postprocess.',
    ].join('\n');

    return () => {
      if (disposed) return;
      disposed = true;
      leaseA?.release();
      leaseB?.release();
      exactLease?.release();
      reacquired?.release();
      exactCache?.dispose();
      deniedCache?.dispose();
      cache?.dispose();
      for (const buffer of transientBuffers) {
        try { buffer.destroy(); } catch { /* Best effort fixture cleanup. */ }
      }
      if (configured) context.unconfigure();
    };
  } catch (error) {
    leaseA?.release();
    leaseB?.release();
    exactLease?.release();
    reacquired?.release();
    exactCache?.dispose();
    deniedCache?.dispose();
    cache?.dispose();
    for (const buffer of transientBuffers) {
      try { buffer.destroy(); } catch { /* Best effort fixture cleanup. */ }
    }
    if (configured) {
      try { context.unconfigure(); } catch { /* Context may already be unavailable. */ }
    }
    throw error;
  }
}
