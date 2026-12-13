import test from 'node:test';
import assert from 'node:assert/strict';
import { snapshotTerraProgrammaticScene } from '../src/terra/renderer/static/static-renderer-programmatic-scene.ts';
import { prepareViewerPatchGiScene } from '../src/terra/viewer/viewer-patch-gi-scene-adapter.ts';
import { programmaticMirroredGiFixture } from './terra-public-programmatic-mirrored-gi-fixture.ts';

test('programmatic mirrored parent reflects both surfaces and preserves patch normals',()=>{
 const a=snapshotTerraProgrammaticScene(programmaticMirroredGiFixture()),b=snapshotTerraProgrammaticScene(programmaticMirroredGiFixture(true));
 const normal=prepareViewerPatchGiScene(a.parsed),mirror=prepareViewerPatchGiScene(b.parsed);
 assert.equal(normal.patches.length,4);assert.equal(mirror.patches.length,4);
 for(let i=0;i<4;i++){const p=normal.patches[i]!,q=mirror.patches[i]!;
  assert.ok(Math.abs(p.center[0]+q.center[0])<1e-6);assert.ok(Math.abs(p.center[1]-q.center[1])<1e-6);
  assert.ok(Math.abs(p.center[2]-q.center[2])<1e-6);assert.ok(Math.abs(p.normal[2]-q.normal[2])<1e-6);
 }
});
