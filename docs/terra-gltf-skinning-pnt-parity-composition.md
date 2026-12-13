# Standalone PNT skinning + parity composition

This prototype composes the production P/N/T skin deformer with a current-frame parity producer and primitive-wide indirect gate. It is not connected to the viewer.

## Scene construction

After the GLB adapter has validated one indexed triangle-list primitive, create one composition from that primitive's base POSITION/NORMAL/TANGENT, JOINTS_0, WEIGHTS_0, joint count, and indexed draw arguments. The factory snapshots each source field once. It then sends the same private JOINTS_0/WEIGHTS_0 snapshot to both production PNT skinning and parity classification.

Create a separate composition for each independently posed primitive instance. The GPU cap is aggregated for the PNT deformer, parity producer, and both gates inside that composition. A scene with multiple instances must sum their estimates and account for any old and candidate scene overlap itself.

## Per-frame submission

Use a single pose palette from the scene pose update:

1. Create one command encoder.
2. Call `composition.beginFrame(palette, encoder)`. It snapshots the palette once and reuses that exact Float32 copy for both consumers. This records PNT skinning and its status gate, then the parity producer and prerequisite-aware parity gate.
3. Begin the render pass and bind the primitive index buffer.
4. Call `frame.draw(pass, (pass, buffers, frontFace) => ...)`. Bind the matching CCW or CW pipeline, the existing material bind group, and the returned position/normal/tangent vertex buffers. The gate's two indirect commands select one pipeline or suppress both.
5. End the pass, finish and submit the encoder once, then call `frame.markSubmitted()`.

The prerequisite-aware finalizer reads the PNT gate's current `instanceCount` after its compute pass. It only enables the parity draw when that count equals one. The parity finalizer rewrites every word of both indirect commands on each submitted frame. No runtime CPU readback is used.

If recording or external draw setup throws, discard the encoder before `frame.abort()`. Do not submit an encoder whose frame was aborted. If device loss happens while a frame is pending, abort it and dispose the composition. Do not submit the same command buffer twice or call frame settlement twice.

## Viewer pipeline seam

A future viewer callsite can replace its source vertex streams for this primitive with `composition.drawBuffers.positions`, `normals`, and `tangents`. It must prepare two otherwise-compatible render pipelines with `frontFace: 'ccw'` and `frontFace: 'cw'`, keep the same material/texture bindings on both, and use the composition frame's draw callback to bind the requested variant. The composition owns the PNT and parity resources; the caller retains ownership of index buffers, textures, materials, and scene pose.

This changes no material ABI. Tangent-space normal mapping may consume the deformed tangent output, but only while the existing PNT subset is satisfied.

## Supported subset and limits

- Positive-parity joint transforms and weighted blended transforms only. Negative or mixed parity is rejected by the existing PNT CPU preflight; the new gate does not broaden that support.
- One JOINTS_0/WEIGHTS_0 set, no morph targets, no two-sided material policy, and no viewer wiring.
- Caller supplies valid matching indices/drawArgs and shared material state. First-instance values require the WebGPU `indirect-first-instance` feature.
- Default maximums are 64 MiB of combined fixed GPU buffers and 64 MiB of CPU snapshot peak per composition. The estimate excludes caller inputs, GPU texture/material resources, driver allocations, and aggregate residency across multiple compositions.
- The browser QA fixture performs setup-only position and pixel readback. The runtime frame path does not read back data.

## Verification

Run `npx tsx --test tests/terra-gltf-skinning-pnt-parity-composition.test.ts`. The browser fixture is `/tests/terra-gltf-skinning-pnt-parity-composition.browser.html`; it exercises two positive-parity poses with real GPU skinning, both culling pipeline variants, indirect draws, and setup-only readback.
