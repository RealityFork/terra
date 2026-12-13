import test from 'node:test';
import assert from 'node:assert/strict';
import {parseStaticSceneGLB} from '../src/terra/gltf/gltf-static-scene.ts';
import {prepareWorldGiBounceSamples} from '../src/terra/renderer/static/static-renderer-world-gi-samples.ts';
import {intersectWorldGiTriangle} from '../src/terra/gi/world/world-gi-triangle.ts';
import {publicWorldGiBounceFixture} from './terra-public-world-gi-bounce-fixture.ts';
test('strict glTF receiver sample hits donor and its directional shadow misses receiver',()=>{
 const scene=parseStaticSceneGLB(publicWorldGiBounceFixture());assert.equal(scene.primitives.length,2);
 const samples=prepareWorldGiBounceSamples([{position:[0,0,.05],normal:[0,0,1]},{position:[0,-.583, .95],normal:[0,0,-1]}],[.8,.7,.6]);
 const ray=[samples[12]!,samples[13]!,samples[14]!] as const;
 const tri=(i:number)=>{const p=scene.primitives[i]!.positions;return {p0:[p[0]!,p[1]!,p[2]!] as const,p1:[p[3]!,p[4]!,p[5]!] as const,p2:[p[6]!,p[7]!,p[8]!] as const,materialId:0,primitiveId:i,doubleSided:false,mirrored:false};};
 const hit=intersectWorldGiTriangle([0,0,.001],ray,tri(1),.001,10);assert.ok(hit);
 const position=[ray[0]*hit.distance,ray[1]*hit.distance,.001+ray[2]*hit.distance] as const;
 const light=[0,-Math.SQRT1_2,-Math.SQRT1_2] as const;
 assert.ok(hit.normal[2]<0);assert.equal(intersectWorldGiTriangle([position[0],position[1],position[2]-.001],light,tri(0),.001,10),null);
});
