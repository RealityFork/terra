# Experimental GPU indexed-indirect skinning gate

This module is an isolated experiment. It does not replace the strict reusable skinning API, is not connected to the viewer, and is not a production performance path.

## Supported input and draw

- One static indexed triangle list with POSITION, NORMAL, JOINTS_0, and WEIGHTS_0 arrays.
- Exactly four influence slots per vertex. All weights must be finite, nonnegative, and sum to 1 within 1e-5; joints and indices must be in range.
- Only Uint16Array or Uint32Array indices; the list must be nonempty and its index count divisible by three.
- The module snapshots the arrays and owns GPU input, output, index, status, and indirect-argument buffers. maxCpuSnapshotBytes defaults to 128 MiB and counts the retained CPU copies of all five arrays.
- The fixed indirect template is { indexCount: indices.length, instanceCount: 1, firstIndex: 0, baseVertex: 0, firstInstance: 0 }. The caller must bind the returned index buffer and format and issue drawIndexedIndirect(returnedArgs, 0). It cannot validate arbitrary caller index buffers or draw offsets because it owns the index buffer and emits only this template.
- A three-element uint16 index array has six data bytes but is allocated in an eight-byte mapped GPU buffer to satisfy WebGPU mappedAtCreation alignment. The draw count remains three.

No extra influences, other vertex attributes, morph targets, textures, animation, instancing, or non-triangle modes are handled here.

## Fail-closed frame contract

updatePose() performs only O(joints) validation: exact matrix count, finite float32-representable values, and affine last row. The GPU skin pass checks each weighted per-vertex blend. A bad vertex sets an atomic status bit; the following finalize pass writes all five indirect arguments, setting both indexCount and instanceCount to zero if any vertex failed. The caller must render through that generated indirect buffer for same-frame all-or-none draw suppression.

The frame must use one encoder in this order:

1. updatePose(matrices).
2. encodeFrame(encoder) (clears status, skins vertices, finalizes indirect arguments).
3. Optional copyValidationStatus(encoder, stagingBuffer).
4. Caller render pass with drawIndexedIndirect.
5. Finish and submit before the next updatePose().

The matrices, outputs, status, and indirect arguments are shared. Multiple unsubmitted frames/encoders for one deformer are unsupported. Async status readback is diagnostic only and can arrive later; the GPU finalizer, not delayed CPU readback, gates the current frame. If the GPU guard fires, affected output vertices are zeroed as a secondary precaution, but correctness relies on the all-zero indirect draw.

## Numeric guards

- Matrix inputs must be finite after float32 conversion and exactly affine (m[3] = m[7] = m[11] = 0, m[15] = 1 in column-major storage).
- Each weighted blend is rejected if its largest 3x3 component is below 1e-8 or above 1e12.
- A blend is rejected if abs(det) <= 1e-3 * maxAbs3x3^3. This deliberately conservative relative threshold avoids unstable inverse-transpose normal transforms; it may reject mathematically invertible but ill-conditioned blends.
- Normal components above 1e15, normal length below 1e-15, and non-finite/out-of-f32-range position or normal results are rejected. WGSL detects non-finite values by finite-range comparisons; NaN fails the comparison and infinities exceed the f32 bound.
- GPU status is an atomic u32: zero means no shader guard fired; any nonzero value means at least one vertex failed. The GPU finalizer fully rewrites all indirect arguments every frame.

## Performance evidence and limits

The browser harness checks CPU-reference positions, valid rendered pixels, same-frame suppression for singular and very large-scale poses, recovery without buffer reallocation, and prints a three-sample CPU pose/encode/submit timing for 10,002 vertices. That timing excludes GPU execution time. The fail-closed path adds one finalize compute dispatch and requires an indirect draw. No timestamp-query GPU benchmark or production workload claim is included.