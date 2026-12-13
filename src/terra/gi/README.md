# Static baked diffuse GI — implementation status

This is a separate, **incomplete** static surface-lighting pipeline. It is not
Lumen or dynamic GI: geometry, material, light or environment changes require
rebaking. Camera movement does not.

Implemented and independently testable:

- Binned-SAH CPU BVH, WebGPU triangle traversal and masked intersections.
- xatlas chart generation, UV-to-world lookup and two-sided chart domains.
- World-space signed SH9 and cosine convolution.
- Experimental GPU path integrator for Lambert materials with optional albedo
  texture array, constant environment, emissive triangles and one directional light. It includes
  visibility, source/BSDF MIS, bounce limit and Russian roulette.
- Eight independently scrambled batches and adaptive sample-count refinement.
- Initial quadtree, 2:1 balancing, gradient fitting and reconstruction.
- Patch subdivision, area-weighted filtered cells, FP16 atlas packing and GPU
  upload/sampling; binary encoding and IndexedDB cache primitives.

Important limitations:

- No complete production scene adapter, top-level buildGI orchestration, automatic
  renderer binding, end-to-end scene cache, or custom visual demonstration.
  Static glTF geometry can be extracted with material and instance provenance.
- No PBR BSDFs, textured emission, nonconstant environment maps,
  point/spot lights or other analytic light types in the path integrator.
  Textured albedo requires a caller-provided array and one shared sampler; it
  has not been wired to glTF images or Sponza.
  Unsupported material parameters are rejected. All source triangles have
  equal selection probability; this can be very inefficient for large scenes.
- Spatial-error driven refinement and its independent control samples are not
  implemented; neither are seamless physical-boundary/UV-seam gutters.
- The initial quadtree and filtered-cell computation scan triangles and are
  intended for small tests until spatial indexing is added.
- The shader lookup has been tested in isolation, not integrated with the
  production material pipeline. No GPU timing, memory usage or final-image
  quality claims have been established.

Focused tests (from the project root):

```sh
npx tsx --test tests/terra-baked-gi.test.ts tests/terra-baked-gi-adaptive.test.ts
npm run build:baked-gi-checks
```

The three HTML pages in `tests/terra-baked-gi-*.browser.html` exercise xatlas
WASM/cache/atlas sampling, GPU BVH traversal, and the restricted path integrator
respectively. Open them through Vite and click their test buttons on a WebGPU
device.
