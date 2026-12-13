# Static frustum-culling proof requirements

Status: **not implemented and not enabled**. These notes and the associated
counterexample tests are preparation for a conservative culler, not a proof of
raster equivalence or a benchmark.

The current static color vertex shader computes, in this order:

```wgsl
let worldPosition = model.model * vec4<f32>(input.position, 1.0);
output.clipPosition = scene.viewProjection * worldPosition;
```

The relevant domain is the *actual uploaded* float32 vertex and uniform data for
each draw, not a higher-precision source transform. The WebGPU clip half-spaces
are `-w <= x,y <= w` and `0 <= z <= w` when depth clipping is enabled.
A whole draw can only be rejected when every vertex of every primitive is
provably strictly outside the same enabled clip half-space. Triangles are convex
in clip space; intersecting or uncertain primitives must remain submitted.
Any GPU invalidity or indeterminate shader output must fail open.

## Why a double-precision box test is not enough

- With model translation `2^25`, source `x=1.5`, and VP translation
  `-2^25`, real arithmetic gives clip `x=1.5,w=1`, outside the right
  plane. A permitted float32 evaluation rounds the intermediate world position
  to `2^25`, then gives clip `x=0,w=1`, inside. The test adds bounded y/z
  terms and gives a nondegenerate simulated triangle that the naive double test
  would reject. It is a numerical counterexample, not an observed GPU result.
- WGSL permits flushing subnormal operation inputs and outputs to zero. Thus a
  strictly negative float32 near-plane distance can become zero and lie on the
  near plane; strict double or f32 sign checks alone are not sufficient.
- A finite real/double intermediate may overflow f32. Under the WGSL finite math
  assumption the resulting runtime value can be indeterminate, so it cannot
  establish a safe reject.
- Negative scale reverses extrema: transforming only `min` and `max` as if
  every coefficient were positive can invert an interval.

WGSL allows either rounding direction for correctly rounded f32 + and *,
reassociation of operations, and fusion when at least as accurate; selected
inputs or outputs can be flushed to zero. The actual implementation is not
required to match `Math.fround` at each expression node. The
`@invariant` qualifier does not make JavaScript's evaluation equivalent.
Relevant specifications:
- https://www.w3.org/TR/WGSL/#floating-point-evaluation
- https://www.w3.org/TR/WGSL/#floating-point-accuracy
- https://www.w3.org/TR/WGSL/#reassociation-and-fusion
- https://www.w3.org/TR/webgpu/#primitive-clipping

## Conditions for a future implementation

1. Define a mathematically derived outward interval/error envelope that covers
   all legal WGSL evaluations of both matrix-vector operations, including
   association/fusion choices, rounding in either direction and zero flushing.
   Account separately for CPU double rounding when constructing the envelope.
   Prove intermediate f32 operations finite for every vertex within each
   certified source box; otherwise return `keep`. A fixed epsilon or sampled
   empirical agreement is not a proof. In particular, coefficient cancellation
   makes a margin based solely on the final clip coordinate unsafe.
2. Cover the actual pipeline vertex expression and vertex format, clipping
   mode and transform upload. Bounds must contain *all* uploaded vertices of
   the submitted indexed draw. No quantized/deformed/displaced geometry is
   eligible unless the uploaded coordinates and transform are separately proven.
   Matrix updates, scene replacement and model overrides require coherent,
   generation-scoped invalidation.
3. Near-plane, zero/negative or uncertain w, non-finite inputs, arithmetic
   overflow, malformed/untrusted bounds, unsupported pipeline states and any
   value outside the proof domain return `keep`. No synchronous GPU readback
   or previous-frame visibility inference.
4. Treat OPAQUE/MASK/BLEND geometry consistently. Filtering may preserve the
   original order of surviving opaque draws and the existing depth-sorted blend
   order; it must not rewrite material, depth, sorting or transparency behavior.
   Mirrored/nonuniform transforms are allowed only when their full interval is
   handled conservatively.
5. Validate the proof separately from functionality: interval bounds against
   an independent high-precision oracle and adversarial association/order/flush
   emulations; then real GPU on/off pixel comparisons at clip planes, near
   plane, extreme transforms and transparent overlap, followed by Sponza camera
   path captures and submission/timing diagnostics. Passing a GPU fixture is
   evidence for that device, not a universal arithmetic proof.

The source-only benchmark reported all 405 draw calls. A culler may reduce work
on this scene, but no improvement or correctness guarantee is claimed here.
