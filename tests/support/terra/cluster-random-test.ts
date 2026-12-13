import { createClusterCullGpuResources, type ClusterCullInput, type FrustumPlane } from '../../../src/terra/geometry/cluster-cull-gpu.ts';

const output = document.querySelector<HTMLElement>('#result')!;
async function run(): Promise<void> {
  if (!navigator.gpu) throw new Error('WebGPU unavailable');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('No WebGPU adapter');
  const device = await adapter.requestDevice();
  const planes: FrustumPlane[] = [
    [1.0009, 0, 0, 10.009], [-1, 0, 0, 10],
    [0, 1, 0, 10], [0, -1, 0, 10],
    [0, 0, 1, 0], [0, 0, -1, 10],
  ];
  let seed = 0x782fa6b1;
  const random = () => {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return seed / 0x100000000;
  };
  const clusters: ClusterCullInput[] = Array.from({ length: 4096 }, () => ({
    center: [random() * 32 - 16, random() * 32 - 16, random() * 20 - 5],
    radius: random() * 1.5,
    firstIndex: 0,
    indexCount: 3,
  }));
  clusters.push(
    { center: [-11, 0, 5], radius: 1, firstIndex: 0, indexCount: 3 },
    { center: [-10.9999999, 0, 5], radius: 1, firstIndex: 0, indexCount: 3 },
  );
  const resources = await createClusterCullGpuResources(device, clusters, planes);
  const bytes = clusters.length * 20;
  const readback = device.createBuffer({ size: bytes, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  device.pushErrorScope('validation');
  const encoder = device.createCommandEncoder();
  resources.encode(encoder);
  encoder.copyBufferToBuffer(resources.indirectBuffer, 0, readback, 0, bytes);
  device.queue.submit([encoder.finish()]);
  const error = await device.popErrorScope();
  if (error) throw new Error(error.message);
  await readback.mapAsync(GPUMapMode.READ);
  const data = new DataView(readback.getMappedRange());
  let falselyCulled = 0, culled = 0, conservativelyKept = 0;
  for (let i = 0; i < clusters.length; i++) {
    const sphere = clusters[i]!;
    const intersects = planes.every((p) =>
      p[0] * sphere.center[0] + p[1] * sphere.center[1] +
      p[2] * sphere.center[2] + p[3] >= -sphere.radius * Math.hypot(p[0], p[1], p[2]));
    const gpuVisible = data.getUint32(i * 20 + 4, true) !== 0;
    if (intersects && !gpuVisible) falselyCulled++;
    if (!gpuVisible) culled++;
    if (!intersects && gpuVisible) conservativelyKept++;
  }
  readback.unmap();
  readback.destroy();
  resources.destroy();
  device.destroy();
  if (falselyCulled !== 0 || culled === 0) {
    throw new Error(`Incorrect culling: ${falselyCulled} false negatives, ${culled} culled`);
  }
  output.textContent = `PASS — ${clusters.length} spheres; ${culled} culled; 0 false negatives; ${conservativelyKept} conservatively retained.`;
}
void run().catch((error: unknown) => {
  output.textContent = `FAIL — ${error instanceof Error ? error.message : String(error)}`;
  console.error(error);
});
