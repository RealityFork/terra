import test from 'node:test';
import assert from 'node:assert/strict';
import { parseStaticSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';
import { prepareViewerPatchGiScene } from '../src/terra/viewer/viewer-patch-gi-scene-adapter.ts';
import { patchGiShFixture } from './terra-public-patch-gi-sh-fixture.ts';
import { mirroredPatchGiFixture } from './terra-public-mirrored-patch-gi-fixture.ts';

test('mirrored glTF preserves geometry and reflects patch positions while keeping shading normals',()=>{
 const a=parseStaticSceneGLB(patchGiShFixture()),b=parseStaticSceneGLB(mirroredPatchGiFixture());
 assert.deepEqual(a.primitives[0]!.positions,b.primitives[0]!.positions);
 const normal=prepareViewerPatchGiScene(a),mirrored=prepareViewerPatchGiScene(b);
 assert.equal(normal.patches.length,4);assert.equal(mirrored.patches.length,4);
 for(let i=0;i<4;i++){
  const p=normal.patches[i]!,q=mirrored.patches[i]!;
  assert.ok(Math.abs(p.center[0]+q.center[0])<1e-6);
  assert.ok(Math.abs(p.center[1]-q.center[1])<1e-6);assert.ok(Math.abs(p.center[2]-q.center[2])<1e-6);
  assert.ok(Math.abs(p.normal[0]+q.normal[0])<1e-6);
  assert.ok(Math.abs(p.normal[1]-q.normal[1])<1e-6);assert.ok(Math.abs(p.normal[2]-q.normal[2])<1e-6);
 }
});
