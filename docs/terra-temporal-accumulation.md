# Terra temporal radiance accumulation

The temporal accumulation helper is a single compute pass for caller-provided linear radiance, depth, normals, and reprojection coordinates. It is a filter primitive; it does not estimate global illumination or provide a complete temporal rendering pipeline.

## What the helper owns

`createTerraTemporalGpuPass` creates one output radiance buffer, one parameter buffer, a compute pipeline, and a bind group for the supplied input buffers. The current and history input buffers are caller-owned and fixed for the lifetime of that pass. Each `encode()` dispatch writes the same helper-owned output buffer.

The pass applies caller-supplied normalized history UVs with nearest-texel lookup, then rejects out-of-bounds history, invalid history, depth differences over the configured threshold, and normal differences below the configured dot threshold. Accepted history is clamped against the current frame's 3×3 radiance neighborhood before blending. The CPU implementation is a reference for this filtering behavior.

## Caller responsibilities

The caller must provide and manage:

- Current and prior-frame radiance, depth, and normals in the documented buffer layouts.
- A history UV for every current pixel. The filter does not estimate motion or perform world reprojection. `createTerraTemporalHistoryUvFromMotion` only converts caller-provided current-to-history displacements in pixel units into normalized UVs (+X right, +Y down). It preserves out-of-bounds UVs so the filter can reject them and caps input at 4,194,304 pixels.
- Comparable current/history depth values in `[0, 1]`, and normals expressed in a shared coordinate space.
- History validity. Pass `historyValid: false` to reject history after a reset, camera cut, or other invalidation.
- The history lifecycle: ping-pong buffers, copies, and which prior frame becomes the next history.
- Output integration and any copies needed to put the output into a later frame's history.

The helper does not implement a frame graph or ping-pong swap. It does not output depth or normals and does not rebind input buffers after creation. To use its output as later history, the caller must copy or otherwise transfer it into the caller-owned history radiance buffer and keep depth/normals/UV history in step. A resized pass needs new input buffers and a newly created pass because dimensions and bindings are fixed.

The output buffer is separate from the pass's create-time inputs. This prevents input/output aliasing within one pass, but it does not schedule cross-frame hazards or manage aliases between caller-owned buffers.

## Queue order and lifetime

`encode(encoder)` only records commands; it does not submit them. Submit the encoded work before overwriting or reusing its input buffers, changing pass options, or disposing the pass. Queue writes are ordered with submissions: updating a shared input or parameter buffer before submitting earlier encoded work can make that earlier work observe the newer values.

Dispose the pass only after the last submitted command that references its output has completed. The helper does not wait for submissions on the caller's behalf.

## Memory limits

The helper caps each current and history image at 4,194,304 pixels (up to 2048×2048 for a square image) and checks individual buffer sizes against device limits. It does not enforce a total memory budget across caller-owned buffers or other render targets.

At equal maximum current/history dimensions, the storage requirements are approximately:

- Current inputs: 44 bytes per pixel (RGBA radiance 16, depth 4, padded normal 16, history UV 8).
- History inputs: 36 bytes per pixel (RGBA radiance 16, depth 4, padded normal 16).
- Helper output: 16 bytes per current pixel (RGBA radiance).

That is 96 bytes per pixel, or 402,653,184 bytes (384 MiB) at 4,194,304 pixels, plus a 48-byte parameter buffer. This is an arithmetic estimate of the listed buffers, not a measured allocation or a total device-memory bound; it excludes render targets, staging data, allocator overhead, and any additional history buffers owned by the caller. Real devices may impose lower per-buffer or storage-binding limits.

## What the browser quality fixture demonstrates

The temporal quality browser fixture uploads each frame's current and history data from CPU arrays before dispatch. It compares the GPU pass with the CPU reference and exercises a deterministic noisy sequence and a moving depth edge. These results check the filtering operation and its disocclusion decisions. They do not demonstrate a GPU-resident temporal pipeline, automatic history ping-pong, production GI quality, or performance.
