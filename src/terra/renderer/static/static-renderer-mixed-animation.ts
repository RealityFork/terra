import { mat4 } from '../../../math.ts';
import { packModel } from './static-renderer-draw-model.ts';
import { TerraStaticGlbRendererError } from './static-renderer-error.ts';
import type { MixedAnimatedInstance } from './static-renderer-mixed-scene.ts';
import type { TerraStaticDirectionalShadowResources } from './static-renderer-directional-shadow.ts';
import type { DrawPrimitive } from './static-renderer-state.ts';

type SkinScene = MixedAnimatedInstance['scene'];
type SkinFrame = ReturnType<SkinScene['morphSkin']['beginFrame']>;
type DrawKey = SkinScene['morphSkin']['key'];

const drawId = (key: DrawKey) => key.nodeIndex + '/' + key.meshIndex + '/' + key.primitiveIndex;

export function createMixedAnimationRecorder(device: GPUDevice) {
  const drawsByScene = new WeakMap<SkinScene, ReadonlyMap<string, DrawPrimitive>>();
  const model = mat4.create();

  return function begin(instances: Iterable<MixedAnimatedInstance>, pipeline: GPURenderPipeline, shadow?: TerraStaticDirectionalShadowResources) {
    const frames: SkinFrame[] = [];
    let drawCount = 0;
    function cancel() {
      for (const frame of frames) {
        try { frame.cancel(); } catch { /* Preserve the frame error. */ }
      }
      frames.length = 0;
    }
    try {
      for (const { scene, root, animation } of instances) {
        let draws = drawsByScene.get(scene);
        if (!draws) {
          draws = new Map(scene.draws.map(draw => [drawId({
            nodeIndex: draw.instance.nodeIndex, meshIndex: draw.meshIndex, primitiveIndex: draw.primitiveIndex,
          }), draw]));
          if (draws.size !== scene.draws.length || draws.size !== scene.morphSkin.keys.length ||
              scene.morphSkin.keys.some(key => !draws!.has(drawId(key)))) {
            throw new TerraStaticGlbRendererError('Mixed animation resources do not match the selected scene');
          }
          drawsByScene.set(scene, draws);
        }
        const skin = scene.morphSkin;
        if (skin.clip.index !== animation.clipIndex) skin.selectClip(animation.clipIndex);
        const frame = skin.beginFrame(animation.elapsedSeconds, animation.loop, (pass, buffers, _pose, key) => {
          const draw = draws.get(drawId(key))!;
          pass.setPipeline(pipeline);
          pass.setBindGroup(1, draw.materialGroup);
          pass.setBindGroup(2, draw.modelGroup);
          pass.setVertexBuffer(0, buffers.positions);
          pass.setVertexBuffer(1, buffers.normals);
          pass.setVertexBuffer(2, draw.vertex);
          pass.setVertexBuffer(3, buffers.tangents);
          pass.setIndexBuffer(draw.index, 'uint32');
        }, shadow ? (pass, buffers, _pose, key) => {
          const draw = draws.get(drawId(key))!;
          pass.setPipeline(shadow.skinnedCasterPipeline!);
          pass.setBindGroup(0, shadow.lightMatrixGroup);
          pass.setBindGroup(1, draw.modelGroup);
          pass.setVertexBuffer(0, buffers.positions);
          pass.setIndexBuffer(draw.index, 'uint32');
        } : undefined);
        frames.push(frame);
        for (const { modelMatrix, key } of frame.modelMatrices) {
          mat4.multiply(model, root, modelMatrix);
          const packed = packModel(model);
          if (!packed.every(Number.isFinite)) throw new TerraStaticGlbRendererError('Animated scene model exceeds Float32 range');
          device.queue.writeBuffer(draws.get(drawId(key))!.modelBuffer, 0, packed);
        }
        drawCount += draws.size;
      }
    } catch (error) {
      cancel();
      throw error;
    }
    return {
      drawCount,
      encode(encoder: GPUCommandEncoder) {
        for (const frame of frames) frame.encode(encoder);
      },
      drawShadow(pass: GPURenderPassEncoder) {
        for (const frame of frames) frame.drawShadow!(pass);
      },
      draw(pass: GPURenderPassEncoder) {
        for (const frame of frames) frame.draw(pass);
      },
      commit() {
        for (const frame of frames) frame.commit();
        frames.length = 0;
      },
      cancel,
    };
  };
}
