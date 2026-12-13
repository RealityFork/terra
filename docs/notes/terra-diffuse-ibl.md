# Terra diffuse IBL prototype (nine real SH coefficients)

Status: CPU/WGSL SH projection plus optional diffuse-only lighting in the GLB viewer. The viewer toggle defaults off and accepts either a deterministic procedural linear-HDR environment or local Radiance RGBE HDR. The HDR path shares one bounded Worker decode with the separate opt-in specular IBL path. This module itself accepts already-linear RGB; it does not decode RGBE or convert color primaries.

## Mathematical contract

API:

    projectDiffuseEnvironmentSH(linearRgb, width, height, { yawRadians? })

The input is row-major linear-HDR RGB radiance with exactly W * H * 3 finite, non-negative values. It is not an encoded image; this module does not perform sRGB decoding, exposure calibration, or browser color-managed image conversion. Positive yaw rotates environment content about world +Y.

For row v and column u, the texel-center direction before yaw is:

    theta = pi * (v + 1/2) / H
    phi   = 2 pi * (u + 1/2) / W - pi
    d     = (sin(theta) cos(phi), cos(theta), sin(theta) sin(phi))

The image top is +Y and the middle column points +X. A texel's exact spherical area is:

    deltaOmega(v) = (2 pi / W) * (cos(pi v / H) - cos(pi (v + 1) / H))

Projection samples the basis at the center direction and weights by the exact cell area:

    L_i = sum_texels RGB * Y_i(direction) * deltaOmega

The coefficient order is [00, 1-1, 10, 11, 2-2, 2-1, 20, 21, 22] in a Y-up frame:

    Y00  = 0.2820947918
    Y1-1 = 0.4886025119 z      Y10 = 0.4886025119 y      Y11 = 0.4886025119 x
    Y2-2 = 1.0925484306 x z    Y2-1 = 1.0925484306 z y
    Y20  = 0.3153915653 (3 y^2 - 1)
    Y21  = 1.0925484306 x y    Y22 = 0.5462742153 (x^2 - z^2)

These are raw incoming-radiance coefficients stored as nine interleaved RGB triples in Float64Array. Diffuse cosine convolution multiplies each band by A0 = pi, A1 = 2 pi / 3, A2 = pi / 4. evaluateDiffuseIrradianceSH returns the signed truncated expansion. For Lambertian output, evaluateLambertianEnvironmentRadiance computes albedo / pi * max(irradiance, 0) with linear albedo.

equirectangularTexelSolidAngle is exact for a texel cell and tests that all cells sum to 4 pi. The projection still samples Y_i at each texel center; that is finite-resolution midpoint quadrature and is not exact for non-constant basis functions at small resolutions. The tests check convergence of the uniform case instead of asserting exact pi L for an arbitrary small map. The 4,194,304-pixel cap bounds CPU work and source allocation. Narrow bright sources may be missed or aliased at low resolution.

Second-order truncation can ring below zero even when every input texel is non-negative. The raw evaluator deliberately exposes this artifact; only the Lambertian shading helper applies an explicit non-negative clamp. This is not an energy-compensated or positivity-preserving projection.

## GPU check

terra-diffuse-ibl-test.html projects a procedural linear-HDR environment on the CPU, packs the raw coefficients as nine WGSL vec4 values, and renders a sphere with the same WGSL evaluator used by the numeric test pass. Seven offscreen rgba16float readbacks for axis and diagonal normals are compared against CPU Lambertian radiance computed from the packed Float32-equivalent coefficients. The offscreen readback happens before display tone mapping. The generated environment includes values above 1 to exercise HDR scale. Validation error scopes cover pipeline creation, numeric draws, and the sphere draw.

The browser fixture is an implementation check, not a reference image comparison. The CPU test suite includes a separate direct cosine-hemisphere integration oracle over the same equirectangular samples.

`terra-viewer-diffuse-ibl-test.html` renders numeric pixels through the exact `terraViewerShader` used by the GLB viewer. It checks disabled-mode output, uniform radiance against the CPU irradiance evaluator, normal dependence, zero diffuse contribution at metallic=1, roughness independence, HDR values above 1, and Direct/Cluster/Workgroup-style indexed versus indirect draw equivalence. Indirect test draws validate the shader binding/draw contract; they do not run culling or the compaction compute passes.

## Scope and exclusions

- Static, distant diffuse environment illumination only.
- This module computes static diffuse SH only; it has no visibility, shadows, specular term, or dynamic bounce GI. The viewer has a separate specular IBL path using the same static HDR environment. Viewer material occlusion and SSAO can modulate diffuse SH outside this module; they do not provide environment visibility or local probe parallax.
- No browser image decoding. Callers must provide linear HDR radiance; an LDR ImageBitmap is not automatically a calibrated HDR source.
- The SH approximation retains only low-frequency diffuse lighting and cannot reproduce sharp environment detail. Projection integration error also decreases only as the sampled environment resolution increases.

## Sources and implementation provenance

The equations and low-order SH/cosine-convolution approach follow the published derivation in Ramamoorthi and Hanrahan, “An Efficient Representation for Irradiance Environment Maps” (SIGGRAPH 2001): https://cseweb.ucsd.edu/~ravir/6998/papers/envmap.pdf. It gives the irradiance convolution factors and nine-coefficient quadratic approximation. Filament's official rendering documentation independently describes Lambertian albedo / pi times irradiance, spherical area weighting, equirectangular environments, and SH as a low-cost diffuse-light representation: https://google.github.io/filament/main/filament.html.

Terra's TypeScript projection, validation, Y-up mapping, WGSL evaluator, browser fixture, and tests are original implementations of these mathematical ideas. No third-party runtime library or source implementation is copied into this prototype.
