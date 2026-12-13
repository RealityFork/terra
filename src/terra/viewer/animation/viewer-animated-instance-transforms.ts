import type { ViewerSceneInstanceResource } from '../viewer-scene-gpu-stage.ts';
import { determinant3x3, inverseTranspose3x3 } from '../../geometry/normal-transform.ts';

const MODEL_UNIFORM_BYTES = 144;

/** Updates shared model uniforms and marks singular animated instances invisible. */
export function refreshViewerInstanceTransforms(device: GPUDevice | undefined, instances: readonly ViewerSceneInstanceResource[]): number {
  if (!device) return 0;
  const zeroUniforms = new Float32Array(MODEL_UNIFORM_BYTES / 4);
  let skipped = 0;
  for (const instance of instances) {
    const modelMatrix = instance.node.worldMatrix;
    if (![...modelMatrix].every(Number.isFinite)) {
      throw new Error(`Node ${instance.nodeIndex} has a non-finite animated transform.`);
    }
    const determinant = determinant3x3(modelMatrix);
    const scale = Math.max(
      Math.hypot(modelMatrix[0]!, modelMatrix[1]!, modelMatrix[2]!),
      Math.hypot(modelMatrix[4]!, modelMatrix[5]!, modelMatrix[6]!),
      Math.hypot(modelMatrix[8]!, modelMatrix[9]!, modelMatrix[10]!),
    );
    if (!Number.isFinite(determinant) || !Number.isFinite(scale)) {
      throw new Error(`Node ${instance.nodeIndex} has an animated transform outside the viewer numeric range.`);
    }

    let normalMatrix: Float32Array | undefined;
    try {
      normalMatrix = inverseTranspose3x3(modelMatrix);
    } catch (error) {
      if (!(error instanceof RangeError) || !error.message.includes('singular or near-singular')) throw error;
    }
    if (scale === 0 || normalMatrix === undefined) {
      instance.visible = false;
      skipped += 1;
      device.queue.writeBuffer(instance.modelBuffer, 0, zeroUniforms);
      continue;
    }

    const uniforms = new Float32Array(MODEL_UNIFORM_BYTES / 4);
    uniforms.set(modelMatrix, 0);
    uniforms.set(normalMatrix, 16);
    uniforms.set([determinant < 0 ? -1 : 1, 0, 0, 0], 32);
    instance.mirrored = determinant < 0;
    instance.visible = true;
    device.queue.writeBuffer(instance.modelBuffer, 0, uniforms);
  }
  return skipped;
}









