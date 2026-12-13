import { createTerraStaticGlbRenderer } from '../src/terra/renderer/static/static-glb-renderer.ts';
import { createViewerAttributeAwareLodFixtureGlb } from './support/terra/fixtures/viewer-attribute-aware-lod-fixture.ts';
import { parseStaticSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';

const output = document.querySelector<HTMLPreElement>('#result');
const canvas = document.querySelector<HTMLCanvasElement>('#canvas');
const gpuErrors: string[] = [];
let deviceLoss: Promise<void> | undefined;

async function run(): Promise<void> {
  if (!output || !canvas) throw new Error('Fixture DOM is missing');
  if (!navigator.gpu) {
    output.dataset.state = 'skip';
    output.textContent = 'SKIP: WebGPU is unavailable';
    return;
  }
  if (!await navigator.gpu.requestAdapter()) {
    output.dataset.state = 'skip';
    output.textContent = 'SKIP: no WebGPU adapter';
    return;
  }
  const bytes = createViewerAttributeAwareLodFixtureGlb();
  const scene = parseStaticSceneGLB(bytes, undefined, { textureHandling: 'external' });
  const sourceTriangles = scene.scene.meshInstances.reduce((sum, instance) => sum +
    scene.primitives.filter(primitive => primitive.meshIndex === instance.meshIndex)
      .reduce((count, primitive) => count + primitive.indices.length / 3, 0), 0);
  if (scene.scene.meshInstances.length !== 2 || sourceTriangles <= 0) throw new Error('Fixture source geometry changed');
  const renderer = await createTerraStaticGlbRenderer(canvas, { gpuLod: true });
  renderer.device.addEventListener('uncapturederror', event => {
    gpuErrors.push('uncaptured GPU error: ' + event.error.message);
  });
  deviceLoss = renderer.device.lost.then(info => {
    gpuErrors.push('device lost: reason=' + info.reason + ', message=' + info.message);
  });
  let failed = false;
  try {
    await renderer.setScene(bytes);
    const fov = 1;
    const near = 0.1;
    const far = 1000;
    const f = 1 / Math.tan(fov / 2);
    const projection = new Float32Array([f, 0, 0, 0, 0, f, 0, 0,
      0, 0, far / (near - far), -1, 0, 0, near * far / (near - far), 0]);
    let timestamp = 0;
    async function sample(cameraZ: number, afterFrame: number) {
      const view = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, -cameraZ, 1]);
      for (let frame = 0; frame < 120; frame++) {
        const result = await renderer.renderWithGpuLod({
          viewFromWorld: view, projectionFromView: projection, cameraPosition: [0, 0, cameraZ],
          timestampSeconds: timestamp += 1 / 60, verticalFovRadians: fov, nearPlane: near, pixelTolerance: 2,
        });
        if (result.mode !== 'gpu-indirect') throw new Error('GPU LOD fallback: ' + result.reason);
        await renderer.device.queue.onSubmittedWorkDone();
        // Readback publication is asynchronous and is captured at most once per 30 frames.
        await new Promise<void>(resolve => setTimeout(resolve, 0));
        const current = renderer.gpuLodDiagnostics;
        if (current?.state === 'available' && current.frameId !== undefined && current.frameId > afterFrame) return current;
      }
      throw new Error('No new GPU indirect readback after 120 frames');
    }
    const nearSample = await sample(-12, 0);
    const farSample = await sample(300, nearSample.frameId!);
    if (nearSample.visibleInstanceCount !== 2 || farSample.visibleInstanceCount !== 2) {
      throw new Error('Expected both fixture instances visible in both samples: ' + JSON.stringify({ nearSample, farSample }));
    }
    if (!nearSample.visibleInstancesByLevel?.[0]) throw new Error('Near frame did not select source LOD: ' + JSON.stringify(nearSample));
    if (!farSample.visibleInstancesByLevel?.slice(1).some(count => count > 0)) {
      throw new Error('Far frame did not select a reduced LOD: ' + JSON.stringify(farSample));
    }
    const nearTriangles = nearSample.submittedTriangleInstances;
    const farTriangles = farSample.submittedTriangleInstances;
    if (nearTriangles === null || farTriangles === null || farTriangles <= 0 ||
        nearTriangles > sourceTriangles || farTriangles >= nearTriangles) {
      throw new Error('GPU indirect readback did not show fewer far triangles: ' +
        JSON.stringify({ sourceTriangles, nearSample, farSample }));
    }
    output.dataset.state = 'pass';
    output.textContent = 'PASS: real public GPU LOD indirect readback\n' +
      JSON.stringify({ sourceTriangles, nearSample, farSample }, null, 2);
  } catch (error) {
    failed = true;
    throw error;
  } finally {
    try { await renderer.dispose(); } catch (error) {
      gpuErrors.push('renderer disposal failed: ' + String(error));
      if (!failed) throw error;
    }
  }
}

void run().catch(async error => {
  // Loss notification and uncaptured error events can arrive after the original rejection.
  if (deviceLoss) await Promise.race([deviceLoss, new Promise<void>(resolve => setTimeout(resolve, 250))]);
  if (output) {
    output.dataset.state = 'fail';
    output.textContent = 'FAIL: ' + (error instanceof Error ? error.stack ?? error.message : String(error)) +
      (gpuErrors.length ? '\n' + gpuErrors.join('\n') : '\nNo GPU loss/uncaptured error was reported within 250 ms.');
  }
});
