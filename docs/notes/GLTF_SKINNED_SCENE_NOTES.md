# Experimental skinned GLB adapter

`parseSkinnedSceneGLB` is a narrow CPU import path for a self-contained glTF 2.0 binary GLB. It is not a general glTF importer and is not wired into the viewer.

Supported input:

- One embedded core buffer with no URI; the parser keeps the GLB BIN payload as a `Uint8Array.subarray` view and does not repack or duplicate it.
- One selected scene, a normal Terra scene graph, mesh nodes that each bind one skin, and indexed TRIANGLES primitives.
- Primitive attributes `POSITION`, `NORMAL`, `JOINTS_0`, `WEIGHTS_0`, and optional `TEXCOORD_0`. Positions/normals are unnormalized FLOAT VEC3; joints are unnormalized UBYTE/USHORT VEC4; weights are FLOAT VEC4 or normalized UBYTE/USHORT VEC4; UVs are FLOAT VEC2 or normalized UBYTE/USHORT VEC2 and are retained as Float32 pairs. All attribute counts must agree.
- Core material descriptors: base color factor, metallic/roughness factors, emissive factor, alpha settings, double-sided flag, and core textureInfo references. Material descriptor objects are shared between primitives bound to the same source material. A primitive without a material points to the shared implicit default descriptor.
- Core texture references to embedded PNG/JPEG images in bufferViews. Texture, sampler, image, MIME type, and byte-range references are validated during import. Actual image decoding is lazy via `resolveTextureImages()`, using the existing asynchronous Terra image resolver.
- Skin joints and optional FLOAT MAT4 inverse-bind matrices through the existing skin reader.
- Existing translation/rotation/scale animation clips. The adapter checks animation target node references against the selected scene before passing a shallow sanitized JSON view to the animation preparer.
- CPU deformation through the existing CPU reference skinning routine.

Material and texture descriptors are retained data; they are not rendered by this adapter. No shader, GPU material binding, texture sampling, alpha blending, or material-based draw behavior is implemented here. In particular, a stored `BLEND` alpha mode does not mean transparency rendering is supported. Normal-map links may be retained without `TANGENT`, but no tangent generation or normal-map rendering is provided. Texture references require `TEXCOORD_0`; importing a textured material primitive without UVs fails explicitly.

The adapter rejects extensions, morph weights/targets, extra vertex attributes (including `JOINTS_1` and `WEIGHTS_1`), non-indexed primitives, non-triangle modes, external/data URI buffers or images, mesh nodes without a skin, invalid accessor formats/counts, invalid skin/joint/material/texture references, unsupported texture coordinate sets, and animation paths other than translation/rotation/scale. It does not claim complete glTF schema validation, material rendering, or full glTF coverage.

## Texture resolution and ownership

`resolveTextureImages(options?)` returns the existing `GltfImageResolution` contract. It asynchronously decodes only embedded PNG/JPEG images referenced by `textures[]`; a referenced image is decoded once per result and shared by texture descriptors that point to it. The caller owns each returned resolution and must call its idempotent `dispose()` after uploads/uses complete. Separate calls create separate resolutions and must each be disposed. Parsing the GLB does not decode bitmaps, so it remains usable in Node; calling the resolver requires a browser-like `createImageBitmap` environment unless a decoder is injected.

The resolver enforces its own compressed-byte, dimension, and pixel-count caps. These decoded image allocations are separate from `maxDecodedBytes` and `maxOutputBytes`. The parser retains the input BIN view and image resolver reads the embedded image bufferView without repacking the full BIN.

## Existing importer boundary

The static scene/mesh importer intentionally rejects skins. This adapter does not change that behavior. It first validates the original parsed JSON for extensions and morph fields, validates skin declarations and node bindings with `readGltfSkins`, validates animation target references, and decodes the original accessors. It resolves material descriptors from the original document and validates all texture-to-image, sampler, MIME, and bufferView references before returning. Only then does it make a shallow JSON-only copy that omits `skins` and each node's `skin` field for the existing hierarchy and animation helpers. The original parsed document remains the source for accessors and the original BIN data remains attached; no binary payload is sanitized or re-encoded.

## Memory

No GLB BIN copy/repacking is performed. Accessor decoding allocates Float64 decoded arrays. The adapter retains Float32 positions/normals/weights/UVs, Uint32 indices, and JOINTS_0 expanded to Uint32.

The `maxDecodedBytes` option (128 MiB by default) caps only the aggregate of unique Float64 primitive accessor arrays held in the primitive decode cache. It does not cap inverse-bind accessors decoded by `readGltfSkins`, sampler input/output accessors decoded by `prepareSceneAnimations`, the parsed JSON/BIN, or any later `skinPrimitiveCpu()` call. Those existing helpers decode independently; the accessor reader applies its own per-accessor default cap, not this aggregate cap. `maxOutputBytes` (also 128 MiB by default) caps retained primitive position/normal/index/JOINTS_0/WEIGHTS_0 arrays plus optional TEXCOORD_0 arrays. It excludes decoded accessor arrays, skin/animation data, material/image descriptors, decoded image bitmaps, input storage, and CPU deformation results.

Each `skinPrimitiveCpu()` call re-reads the primitive's POSITION/NORMAL/JOINTS_0/WEIGHTS_0 accessors through the existing CPU reference routine and allocates temporary decoded arrays plus new deformed positions/normals. Repeated calls can therefore allocate again; neither option is a process-wide or per-frame memory bound. This is a correctness/reference path, not a streaming or low-memory decoder.

## Limits

This subset is experimental. It does not implement complete glTF schema validation, extension handling, morphing, multiple influence sets, tangents, material rendering (including alpha blending or normal mapping), GPU skinning, or renderer integration. Material alpha modes and texture links are metadata only. CPU normal deformation follows the existing reference's inverse-transpose of the blended per-vertex linear transform; that is the repository's stated local approximation for varying skin weights.
