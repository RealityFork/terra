import { extractGltfPatchGiGeometry } from '../src/terra/gltf/gltf-patch-gi.ts';
import { evaluateTerraPointLightAtPatch, solveTerraDiffusePatchGiCpu } from '../src/terra/gi/patch/patch-diffuse-gi.ts';
import { createTerraPatchDiffuseGiGpuPass } from '../src/terra/gi/patch/patch-diffuse-gi-gpu.ts';
import { prepareExistingBlendFixture } from './terra-gltf-patch-gi-existing-glb-fixture.ts';

export async function runExistingGltfPatchGiBrowserFixture(): Promise<string> {
  const response = await fetch('/terra-test-blend-animation.glb');
  if (!response.ok) throw new Error('Could not load repository GLB fixture: HTTP ' + response.status);
  const source = prepareExistingBlendFixture(new Uint8Array(await response.arrayBuffer()));
  const geometry = extractGltfPatchGiGeometry([source]);
  const patches = geometry.patches.map((patch) => ({
    ...patch,
    radiance: evaluateTerraPointLightAtPatch(
      patch,
      { position: [0, 0, 0.2], intensity: [8, 7, 6] },
      [],
    ),
  }));
  const expected = solveTerraDiffusePatchGiCpu(patches, geometry.triangles);

  if (!navigator.gpu) throw new Error('WebGPU is unavailable');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('No WebGPU adapter is available');
  const device = await adapter.requestDevice();
  let pass: Awaited<ReturnType<typeof createTerraPatchDiffuseGiGpuPass>> | undefined;
  let readback: GPUBuffer | undefined;
  const diagnostics: string[] = [];
  const onError = (event: Event) => diagnostics.push((event as GPUUncapturedErrorEvent).error.message);
  device.addEventListener('uncapturederror', onError);
  try {
    pass = await createTerraPatchDiffuseGiGpuPass(device, geometry.patches.length, geometry.triangles.length);
    readback = device.createBuffer({
      label: 'existing GLB patch GI fixture readback only',
      size: pass.capacity.outputBufferBytes,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    const output = pass.encode(patches, geometry.triangles);
    const encoder = device.createCommandEncoder({ label: 'existing GLB patch GI fixture readback encoder' });
    encoder.copyBufferToBuffer(output, 0, readback, 0, pass.capacity.outputBufferBytes);
    device.queue.submit([encoder.finish()]);
    await readback.mapAsync(GPUMapMode.READ);
    const actual = new Float32Array(readback.getMappedRange().slice(0));
    readback.unmap();

    for (let patch = 0; patch < expected.length / 3; patch += 1) {
      for (let channel = 0; channel < 3; channel += 1) {
        const cpu = expected[patch * 3 + channel]!;
        const gpu = actual[patch * 4 + channel]!;
        if (!Number.isFinite(gpu) || Math.abs(gpu - cpu) > 2e-5) {
          throw new Error('CPU/GPU mismatch at patch ' + patch + ', channel ' + channel + ': ' + gpu + ' vs ' + cpu);
        }
      }
    }
    if (diagnostics.length) throw new Error('Uncaptured WebGPU error: ' + diagnostics.join('; '));
    return 'PASS repository BLEND GLB parsed and extracted; CPU/GPU match for selected opaque backing (indirect output is zero because both patches are coplanar).';
  } finally {
    device.removeEventListener('uncapturederror', onError);
    try { if (readback?.mapState === 'mapped') readback.unmap(); } catch {}
    try { readback?.destroy(); } catch {}
    try { pass?.dispose(); } finally { device.destroy(); }
  }
}

const status = document.querySelector<HTMLElement>('#status');
if (!status) throw new Error('Missing #status');
void runExistingGltfPatchGiBrowserFixture()
  .then((message) => {
    status.textContent = message;
    status.dataset.state = 'pass';
  })
  .catch((error: unknown) => {
    status.textContent = 'FAIL · ' + (error instanceof Error ? error.message : String(error));
    status.dataset.state = 'fail';
  });
