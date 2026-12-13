import test from 'node:test';
import assert from 'node:assert/strict';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import { parseStaticSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';
import { resolveGltfMaterialDescriptors } from '../src/terra/gltf/materials/gltf-materials.ts';
import { adaptStaticPrimitiveForAttributeAwareLod } from '../src/terra/gltf/gltf-attribute-aware-lod-adapter.ts';
import { prepareAttributeAwareLods } from '../src/terra/geometry/attribute-aware-lod-preparation.ts';
import { assessViewerAttributeAwareLodEligibility } from '../src/terra/viewer/geometry/viewer-attribute-aware-lod-eligibility.ts';
import { uv0UnderUv1LodGpuFixture } from './terra-public-uv0-under-uv1-lod-fixture.ts';

test('normal UV1 keeps seams and authored tangent handedness at every reduced level', () => {
  const bytes = uv0UnderUv1LodGpuFixture('normal-uv1');
  const parsed = parseStaticSceneGLB(bytes, undefined, { textureHandling:'external', textureTransformHandling:'external', punctualLightsHandling:'external' });
  const doc = parseGLB(bytes).json as Record<string, any>;
  const material = resolveGltfMaterialDescriptors(doc, doc.textures.length,
    { textureTransformHandling:'external', punctualLightsHandling:'external' }).materials[0]!;
  const original = parsed.primitives[0]!;
  const uv0 = original.attributes.TEXCOORD_0!, uv1 = original.attributes.TEXCOORD_1!, tangent = original.attributes.TANGENT!;
  const uv0Values = uv0.values.slice(), tangentValues = tangent.values.slice();
  const groups = new Map<string,number[]>();
  for (let i=0;i<original.positions.length/3;i++) {
    const key = Array.from(original.positions.slice(i*3,i*3+3)).join(',');
    const members = groups.get(key) ?? []; members.push(i); groups.set(key,members);
  }
  let seams = 0;
  for (const members of groups.values()) {
    if (members.length < 2) continue;
    const [first, ...rest] = members;
    for (const i of rest) {
      uv0Values[i*2] = uv0Values[first!*2]!; uv0Values[i*2+1] = uv0Values[first!*2+1]!;
      if (uv1.values[i*2] !== uv1.values[first!*2] || uv1.values[i*2+1] !== uv1.values[first!*2+1]) {
        tangentValues[i*4+3] = -1; seams++;
      }
    }
  }
  assert.ok(seams > 0, 'fixture has a UV1-only split with differing tangent handedness');
  const primitive = { ...original, attributes: { ...original.attributes,
    TEXCOORD_0:{...uv0,values:uv0Values}, TANGENT:{...tangent,values:tangentValues} } };
  const candidate = { primitive,material,isStatic:true,hasAnimation:false,hasSkin:false,morphTargetCount:0,
    sourceAttributesAreStable:true,requestedTargets:[150,80],instanceCount:2 };
  assert.equal(assessViewerAttributeAwareLodEligibility(candidate).eligible,false,'opt-in remains required');
  assert.equal(assessViewerAttributeAwareLodEligibility({...candidate,allowNormalUv1:true}).eligible,true);
  const input = adaptStaticPrimitiveForAttributeAwareLod(primitive);
  const originalUv1 = input.attributes.TEXCOORD_1!.slice(), originalTangent = input.attributes.TANGENT!.slice();
  const result = prepareAttributeAwareLods(input,{targetTriangleCounts:[150,80]});
  assert.ok(result.levels.length > 1 && result.levels.at(-1)!.triangleCount < result.levels[0]!.triangleCount);
  const seamPairs = new Set<string>();
  for (const members of groups.values()) {
    if (members.length < 2) continue;
    const uvs = new Set(members.map(i => Array.from(originalUv1.slice(i*2,i*2+2)).join(',')));
    if (uvs.size < 2) continue;
    for (const i of members) seamPairs.add(Array.from(original.positions.slice(i*3,i*3+3)).join(',') + '/' +
      Array.from(originalUv1.slice(i*2,i*2+2)).join(',') + '/' + originalTangent[i*4+3]);
  }
  for (const level of result.levels) {
    const normals=level.attributes.NORMAL!, tangents=level.attributes.TANGENT!, coords=level.attributes.TEXCOORD_1!;
    const seen=new Set<string>();
    for (let i=0;i<level.positions.length/3;i++) {
      const n=Array.from(normals.slice(i*3,i*3+3)), t=Array.from(tangents.slice(i*4,i*4+4));
      assert.ok(Math.abs(Math.hypot(...n)-1)<1e-4 && Math.abs(Math.hypot(...t.slice(0,3))-1)<1e-4);
      assert.ok(Math.abs(n[0]!*t[0]!+n[1]!*t[1]!+n[2]!*t[2]!)<.051 && Math.abs(t[3]!)===1);
      seen.add(Array.from(level.positions.slice(i*3,i*3+3)).join(',') + '/' +
        Array.from(coords.slice(i*2,i*2+2)).join(',') + '/' + t[3]);
    }
    for (const seam of seamPairs) assert.ok(seen.has(seam),'UV1 seam/tangent pair must survive');
  }
  assert.deepEqual(input.attributes.TEXCOORD_1,originalUv1);
  assert.deepEqual(input.attributes.TANGENT,originalTangent);
  const badValues=tangentValues.slice(); badValues[0] *= 3; badValues[1] *= 3; badValues[2] *= 3;
  const malformed={...primitive,attributes:{...primitive.attributes,TANGENT:{...tangent,values:badValues}}};
  assert.ok(assessViewerAttributeAwareLodEligibility({...candidate,primitive:malformed,allowNormalUv1:true}).reasons.includes('malformed-attribute'));
});
