import test from 'node:test';
import assert from 'node:assert/strict';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import { resolveGltfTextureTransform } from '../src/terra/gltf/materials/gltf-texture-transform.ts';
import { aoUv1OnlyFixture } from './terra-public-ao-uv1-only-fixture.ts';

test('AO-only controls use real UV1 or equivalent UV0 and isolate malformed cases', () => {
  for (const kind of ['core','override','reference','off','missing','malformed','requires-uv0'] as const) {
    const doc=parseGLB(aoUv1OnlyFixture(kind)).json as Record<string,any>;
    const attrs=doc.meshes[0].primitives[0].attributes, material=doc.materials[0];
    assert.equal(attrs.TEXCOORD_0!==undefined,kind==='reference');
    assert.equal(attrs.TEXCOORD_1===undefined,kind==='missing');
    assert.equal(resolveGltfTextureTransform(doc,material.occlusionTexture).texCoord,kind==='reference'?0:1);
    assert.equal(material.occlusionTexture.strength,kind==='off'?0:1);
    assert.equal(material.pbrMetallicRoughness.baseColorTexture!==undefined,kind==='requires-uv0');
    if(kind==='malformed')assert.equal(doc.accessors[attrs.TEXCOORD_1].type,'SCALAR');
  }
});
