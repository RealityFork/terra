import test from 'node:test';
import assert from 'node:assert/strict';
import {parseStaticSceneGLB} from '../src/terra/gltf/gltf-static-scene.ts';
import {screenDiffuseSourceEligibility} from '../src/terra/gi/screen/screen-diffuse-source.ts';
import {publicWorldGiBounceFixture} from './terra-public-world-gi-bounce-fixture.ts';

test('source prepass admits only verified static unoccluded diffuse materials',()=>{
 const scene=parseStaticSceneGLB(publicWorldGiBounceFixture()),material=scene.materials[0]!,primitive=scene.primitives[0]!;
 const options={staticScene:true,extensionsSupported:true,unoccludedDiagnostic:true};
 assert.equal(screenDiffuseSourceEligibility(material,primitive,options).state,'ready');
 assert.equal(screenDiffuseSourceEligibility(material,primitive,{...options,unoccludedDiagnostic:false}).state,'unavailable');
 assert.equal(screenDiffuseSourceEligibility({...material,alphaMode:'MASK'},primitive,options).state,'unavailable');
 assert.equal(screenDiffuseSourceEligibility({...material,metallicFactor:1},primitive,options).state,'unavailable');
 assert.equal(screenDiffuseSourceEligibility({...material,emissiveFactor:new Float32Array([1,0,0])},primitive,options).state,'unavailable');
 assert.equal(screenDiffuseSourceEligibility(material,{...primitive,normals:null},options).state,'unavailable');
});
