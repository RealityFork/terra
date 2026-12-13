import assert from 'node:assert/strict';
import test from 'node:test';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import { resolveGltfMaterialDescriptors } from '../src/terra/gltf/materials/gltf-materials.ts';
import { parseStaticGLB } from '../src/terra/gltf/gltf-static-mesh.ts';
import { adaptStaticPrimitiveForAttributeAwareLod } from '../src/terra/gltf/gltf-attribute-aware-lod-adapter.ts';
import { adaptAttributeAwareLodSet } from '../src/terra/geometry/attribute-aware-instance-lod.ts';
import { prepareAttributeAwareLods } from '../src/terra/geometry/attribute-aware-lod-preparation.ts';
import { PerInstancePositionLodSelector } from '../src/terra/geometry/instance-position-lod.ts';
import { simplifyAttributeAwareMesh } from '../src/terra/geometry/mesh-simplify-attributes.ts';
import { assessViewerAttributeAwareLodEligibility } from '../src/terra/viewer/geometry/viewer-attribute-aware-lod-eligibility.ts';
import {
  repackAttributeAwareLodSetForViewer,
  VIEWER_LOD_VERTEX_OFFSETS,
} from '../src/terra/viewer/geometry/viewer-attribute-aware-lod-repack.ts';
import {
  viewerAttributeAwareLodBlockReason,
  viewerAttributeAwareLodSphere,
} from '../src/terra/viewer/geometry/viewer-attribute-aware-lod-runtime.ts';
import { createViewerAttributeAwareTangentLodFixtureGlb } from './support/terra/fixtures/viewer-attribute-aware-tangent-lod-fixture.ts';

function assertTangentFrames(positions: Float32Array, attributes: Readonly<Record<string, Float32Array | undefined>>): void {
  const normals = attributes.NORMAL!;
  const tangents = attributes.TANGENT!;
  assert.equal(normals.length, positions.length);
  assert.equal(tangents.length, positions.length / 3 * 4);
  for (let vertex = 0; vertex < positions.length / 3; vertex += 1) {
    const no = vertex * 3, to = vertex * 4;
    const normalLength = Math.hypot(normals[no]!, normals[no + 1]!, normals[no + 2]!);
    const tangentLength = Math.hypot(tangents[to]!, tangents[to + 1]!, tangents[to + 2]!);
    const dot = normals[no]! * tangents[to]! +
      normals[no + 1]! * tangents[to + 1]! +
      normals[no + 2]! * tangents[to + 2]!;
    assert.ok(Math.abs(normalLength - 1) < 1e-5, `normal ${vertex} is normalized`);
    assert.ok(Math.abs(tangentLength - 1) < 1e-5, `tangent ${vertex} is normalized`);
    assert.ok(Math.abs(dot) < 1e-5, `tangent ${vertex} is orthogonal to its normal`);
    assert.ok(tangents[to + 3] === 1 || tangents[to + 3] === -1, `tangent ${vertex} retains exact handedness`);
  }
}

test('imports an OPAQUE normal-map GLB and prepares reduced LODs with valid tangent frames and seams', () => {
  const bytes = createViewerAttributeAwareTangentLodFixtureGlb();
  const parsed = parseGLB(bytes);
  assert.ok(parsed.bin);
  const staticScene = parseStaticGLB(bytes, {
    sceneHandling: 'external',
    textureHandling: 'external',
    textureTransformHandling: 'external',
  });
  const primitive = staticScene.primitives[0]!;
  const descriptors = resolveGltfMaterialDescriptors(parsed.json, 1, {
    textureTransformHandling: 'external',
  });
  const material = descriptors.materials[0]!;
  assert.equal(material.parameters.alphaMode, 'OPAQUE');
  assert.ok(material.textures.normal);
  assert.equal(material.textures.normal!.texCoord, 0);

  const input = adaptStaticPrimitiveForAttributeAwareLod(primitive);
  const eligible = assessViewerAttributeAwareLodEligibility({
    primitive,
    material,
    isStatic: true,
    hasAnimation: false,
    hasSkin: false,
    morphTargetCount: 0,
    sourceAttributesAreStable: true,
    requestedTargets: [70, 42],
    instanceCount: 2,
  });
  assert.equal(eligible.eligible, true, eligible.reasons.join(', '));
  assertTangentFrames(input.positions, input.attributes);

  const sourceTriangles = input.indices.length / 3;
  const prepared = prepareAttributeAwareLods(input, { targetTriangleCounts: [70, 42] });
  assert.equal(prepared.status, 'prepared');
  assert.equal(prepared.levels[0]!.triangleCount, sourceTriangles);
  const reduction = simplifyAttributeAwareMesh(input, { targetTriangleCount: 70 });
  assert.ok(reduction.outputTriangleCount < sourceTriangles);
  assert.ok(reduction.collapseCount > 0);
  assertTangentFrames(reduction.positions, reduction.attributes);

  const sourceSeam: number[] = [];
  for (let a = 0; a < input.positions.length / 3; a += 1) {
    for (let b = a + 1; b < input.positions.length / 3; b += 1) {
      const ap = a * 3, bp = b * 3;
      if (input.positions[ap] === input.positions[bp] &&
          input.positions[ap + 1] === input.positions[bp + 1] &&
          input.positions[ap + 2] === input.positions[bp + 2] &&
          input.attributes.TEXCOORD_0![a * 2] !== input.attributes.TEXCOORD_0![b * 2] &&
          input.attributes.TANGENT![a * 4 + 3] !== input.attributes.TANGENT![b * 4 + 3]) {
        sourceSeam.push(a, b);
        break;
      }
    }
    if (sourceSeam.length > 0) break;
  }
  assert.equal(sourceSeam.length, 2, 'fixture has a duplicated mirrored UV seam with opposite tangent handedness');
  const mappedA = reduction.sourceVertexToOutputVertex[sourceSeam[0]!]!;
  const mappedB = reduction.sourceVertexToOutputVertex[sourceSeam[1]!]!;
  assert.notEqual(mappedA, 0xffff_ffff);
  assert.notEqual(mappedB, 0xffff_ffff);
  assert.notEqual(mappedA, mappedB, 'seam endpoints remain separate through reduction');
  assert.notEqual(
    reduction.attributes.TANGENT![mappedA * 4 + 3],
    reduction.attributes.TANGENT![mappedB * 4 + 3],
  );
  assert.notEqual(
    reduction.attributes.TEXCOORD_0![mappedA * 2],
    reduction.attributes.TEXCOORD_0![mappedB * 2],
  );

  // The viewer's direct LOD gate allows this static, OPAQUE UV0 material.
  assert.equal(viewerAttributeAwareLodBlockReason({
    enabled: true,
    sceneHasAnimation: false,
    sceneHasSkin: false,
    sceneHasMorphTargets: false,
    ssaoEnabled: false,
    shadowsEnabled: false,
    clusterEnabled: false,
    compactEnabled: false,
  }), undefined);

  // Follow the production CPU path through repacking and per-instance selection.
  // This verifies the exact viewer vertex slots consumed by the normal-map draw;
  // it does not claim a GPU render or bound normal-map appearance error.
  const repacked = repackAttributeAwareLodSetForViewer(prepared);
  const selector = new PerInstancePositionLodSelector();
  const cameraView = new Float32Array(16);
  cameraView[0] = cameraView[5] = cameraView[10] = cameraView[15] = 1;
  cameraView[14] = -60;
  const selected = selector.select(
    adaptAttributeAwareLodSet(prepared),
    viewerAttributeAwareLodSphere(input.positions),
    cameraView,
    { verticalFovRadians: Math.PI * 50 / 180, viewportHeightPixels: 1440, nearPlane: 0.1 },
    { pixelTolerance: Number.MAX_SAFE_INTEGER },
  );
  assert.ok(selected.selection.levelIndex > 0, 'far normal-map instance selects a reduced level');
  const selectedPrepared = prepared.levels[selected.selection.levelIndex]!;
  const selectedViewer = repacked[selected.selection.levelIndex]!;
  assert.equal(selectedViewer.indexCount, selectedPrepared.indices.length);
  assert.deepEqual(selectedViewer.indices, selectedPrepared.indices);
  for (let vertex = 0; vertex < selectedViewer.vertexCount; vertex += 1) {
    const normalOffset = vertex * 16 + VIEWER_LOD_VERTEX_OFFSETS.NORMAL;
    const tangentOffset = vertex * 16 + VIEWER_LOD_VERTEX_OFFSETS.TANGENT;
    const n = selectedViewer.vertices;
    const dot = n[normalOffset]! * n[tangentOffset]! +
      n[normalOffset + 1]! * n[tangentOffset + 1]! +
      n[normalOffset + 2]! * n[tangentOffset + 2]!;
    assert.ok(Math.abs(dot) < 1e-5, 'viewer-packed tangent remains orthogonal to packed normal');
    assert.ok(n[tangentOffset + 3] === 1 || n[tangentOffset + 3] === -1,
      'viewer-packed tangent retains its handedness');
  }
});
