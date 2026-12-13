# Adaptive exposure viewer integration scratch plan

This is a preparation note only. No viewer or HTML source was edited.

## Current viewer path

Inspection of the current glb-viewer.ts shows these integration points:

- Globals hold toneMapLayout, toneMapBindGroup, bloomToneMapBindGroup, toneMapPipeline, and textureBloom near lines 813–822.
- The existing one-binding tone-map pipeline is built by makeToneMapLayout() / createToneMapPipeline() near 2554–2588, then initialized near 2867–2868.
- Render-target resize replaces hdrColorTexture, rebuilds toneMapBindGroup, and asynchronously resizes bloom near 3995–4045.
- CSM receiver frames tone-map in encodeViewerCsmReceiverFrame() near 4273–4338.
- The ordinary render frame optionally submits a scene encoder before morph post-draws, then creates/uses postEncoder, encodes bloom, tone maps, encodes edge-AA, and submits near 5365–5422.
- The current UI groups Bloom and LDR edge smoothing in terra-glb-viewer.html near 129–136.

## Minimal implementation after viewer handoff

1. Add a default-off adaptive-exposure control beside Bloom. Keep the original tone-map path as the fallback whenever the option is off or its GPU resources are unavailable.
2. Add a two-binding tone-map layout and pipeline using the existing exported terraAdaptiveExposureToneMapShader: binding 0 is the selected HDR input view, binding 1 is the exposure state storage buffer. Prepare one bind group for the plain HDR target and another for the bloom output; exposure analysis always reads the original HDR target so bloom glow does not bias scene exposure.
3. Build createTerraAdaptiveExposure(device, width, height, hdrColorTexture, config) for each render-target generation. It binds the HDR source and writes [meanLogLuminance, exposure] in GPU storage. Publish a candidate only after device/request/target-generation checks succeed.
4. In the ordinary final encoder, after all scene/morph draws and after optional bloom encoding, call beginFrame(postEncoder, { deltaSeconds, cameraCut }) before the tone-map pass. Use the exposure tone-map bind group for the selected source, preserve edgeAaFrame.toneMapTargetView ?? canvasView, then encode the existing edge-AA postpass. After queue submission call the exposure token's markSubmitted(). If any later recording step abandons the encoder, call cancel() and never submit that partial encoder.
5. Apply the same ordering inside encodeViewerCsmReceiverFrame(). The regular CSM controller submits internally; capture its exposure token in the receiver callback and mark it submitted only after submitFrame() returns. The morph+skin CSM recording path submits externally; mark its token after that explicit queue submission.
6. Set a one-shot reset flag on scene replacement, camera reset/cut, and render-target resize. Consume it only after a successfully submitted exposure frame; do not reset every animation frame.
7. Teardown on toggle-off, replacement, resize, device loss, and unload. Resize must retain the old HDR texture until its last submitted work and exposure helper fence complete; only then destroy the old source. On failure, disable adaptive exposure and use the existing direct tone-map path.

## Existing prepared seam and checks

- recordTerraAdaptiveToneMappedFrame() now accepts a generic output target, including a GPUTextureView; its regression covers exposure compute → selected bloom tone input → edge-AA postpass → submit → markSubmitted(), and cancellation on a dropped encoder.
- Targeted command: node .\node_modules\tsx\dist\cli.mjs --test tests\terra-adaptive-exposure.test.ts tests\terra-adaptive-exposure-tone-map.test.ts (9/9 at preparation checkpoint).
- Isolated TypeScript check for the helper/browser fixtures passed. The actual GPU route is /tests/terra-adaptive-exposure-tone-map.browser.html; GPU verification is pending.
- Do not export through the public barrel until the independent review and public API ownership are agreed.

## Explicit limits

The algorithm measures finite forward HDR color in rgba16float and adapts from the geometric mean of Rec.709 luminance. The helper-owned scratch/state/parameter buffers are bounded by its plan; the cap excludes source textures, hidden driver memory, viewer resources, and aggregate tab memory. This is an experimental tone-exposure control, not a physically calibrated camera model and carries no performance claim.
