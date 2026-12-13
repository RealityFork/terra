import type {
  GltfGpuMorphSkinPntDrawBuffers,
  GltfGpuMorphSkinPntInstance,
  GltfGpuMorphSkinPntPassRole,
  GltfGpuMorphSkinPntMultiPassFrame,
} from './gltf-morph-skin-pnt.ts';
import type { GltfGpuMorphPntPassSetup } from './gltf-morph-pnt-fail-closed.ts';

/**
 * Caller-owned two-pass transaction over one morph→skin P/N/T pose and its
 * existing same-frame indirect validity gate.
 *
 * Exactly one shadow depth pass and one color pass must be recorded into the
 * same command encoder. The producer compute, status aggregation and indirect
 * args are encoded once, then both passes issue an indirect draw using those
 * same args and the same deformed buffers. The helper never submits, reads
 * back, owns the index buffer, allocates the shadow map, or creates pipelines.
 *
 * Bind the matching indexed OPAQUE primitive in both setup callbacks. On any
 * encode/draw exception discard the entire encoder before cancel(). Call
 * commit() only after submitting it. Keep the instance and caller-owned
 * resources alive through submit. Alpha-tested casters, shadow-map receivers,
 * model-matrix policy, cascades and viewer integration are outside this
 * prototype.
 */
export interface GltfMorphSkinPntShadowCasterFrame {
  /** Record morph/skin + gate and the shadow depth draw. */
  encodeShadow(
    encoder: GPUCommandEncoder,
    depthPass: GPURenderPassDescriptor,
    setupDrawState: (pass: GltfGpuMorphPntPassSetup, buffers: GltfGpuMorphSkinPntDrawBuffers) => void,
  ): void;
  /** Record the color draw for the exact same pose in that same encoder. */
  encodeColor(
    encoder: GPUCommandEncoder,
    colorPass: GPURenderPassDescriptor,
    setupDrawState: (pass: GltfGpuMorphPntPassSetup, buffers: GltfGpuMorphSkinPntDrawBuffers) => void,
  ): void;
  /** Call after queue.submit() for the encoder containing both pass roles. */
  commit(): void;
  /** Call only after discarding any encoder touched by either pass. */
  cancel(): void;
}

export function beginGltfMorphSkinPntShadowCasterFrame(
  instance: GltfGpuMorphSkinPntInstance,
  weights: ArrayLike<number>,
  jointMatrices: ArrayLike<number>,
): GltfMorphSkinPntShadowCasterFrame {
  if (!instance || typeof instance !== 'object') throw new TypeError('morph+skin PNT instance is required');
  const frame: GltfGpuMorphSkinPntMultiPassFrame = instance.beginMultiPassFrame(weights, jointMatrices);
  let encoderOwner: GPUCommandEncoder | undefined;
  let encoded = false;
  let failed = false;
  let closed = false;
  const roles = new Set<GltfGpuMorphSkinPntPassRole>();

  const encodePass = (
    role: GltfGpuMorphSkinPntPassRole,
    encoder: GPUCommandEncoder,
    descriptor: GPURenderPassDescriptor,
    setupDrawState: (pass: GltfGpuMorphPntPassSetup, buffers: GltfGpuMorphSkinPntDrawBuffers) => void,
  ): void => {
    if (closed) throw new Error('morph+skin shadow/color frame is closed');
    if (failed) throw new Error('morph+skin frame is poisoned; discard its encoder and cancel');
    if (roles.has(role)) throw new Error('morph+skin pass role ' + role + ' may be recorded only once');
    if (!encoder || typeof encoder !== 'object') throw new TypeError('command encoder is required');
    if (!descriptor || typeof descriptor !== 'object') throw new TypeError('render-pass descriptor is required');
    if (typeof setupDrawState !== 'function') throw new TypeError('draw-state setup callback is required');
    if (role === 'shadow') {
      if (!descriptor.depthStencilAttachment) throw new TypeError('shadow role requires a depth attachment');
      if (descriptor.colorAttachments !== undefined && Array.from(descriptor.colorAttachments).length !== 0) {
        throw new TypeError('shadow role must not have color attachments');
      }
    } else if (descriptor.colorAttachments === undefined || Array.from(descriptor.colorAttachments).length === 0) {
      throw new TypeError('color role requires at least one color attachment');
    }
    if (encoderOwner && encoderOwner !== encoder) throw new Error('shadow and color roles must share the same command encoder');

    encoderOwner ??= encoder;
    try {
      if (!encoded) {
        frame.encode(encoder);
        encoded = true;
      }
      const renderPass = encoder.beginRenderPass(descriptor);
      try {
        frame.drawPass(role, renderPass, setupDrawState);
      } finally {
        renderPass.end();
      }
      roles.add(role);
    } catch (error) {
      failed = true;
      throw error;
    }
  };

  return Object.freeze({
    encodeShadow(
      encoder: GPUCommandEncoder,
      depthPass: GPURenderPassDescriptor,
      setupDrawState: (pass: GltfGpuMorphPntPassSetup, buffers: GltfGpuMorphSkinPntDrawBuffers) => void,
    ): void {
      encodePass('shadow', encoder, depthPass, setupDrawState);
    },
    encodeColor(
      encoder: GPUCommandEncoder,
      colorPass: GPURenderPassDescriptor,
      setupDrawState: (pass: GltfGpuMorphPntPassSetup, buffers: GltfGpuMorphSkinPntDrawBuffers) => void,
    ): void {
      encodePass('color', encoder, colorPass, setupDrawState);
    },
    commit(): void {
      if (closed) throw new Error('morph+skin shadow/color frame is closed');
      if (failed || !encoded || roles.size !== 2 || !roles.has('shadow') || !roles.has('color')) {
        throw new Error('commit requires one successful shadow and one color draw');
      }
      frame.commit();
      closed = true;
    },
    cancel(): void {
      if (closed) return;
      frame.cancel();
      closed = true;
    },
  });
}
