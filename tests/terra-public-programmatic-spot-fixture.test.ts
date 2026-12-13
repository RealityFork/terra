import test from 'node:test';
import assert from 'node:assert/strict';
import { snapshotTerraProgrammaticScene } from '../src/terra/renderer/static/static-renderer-programmatic-scene.ts';
import { programmaticSpotFixture } from './terra-public-programmatic-spot-fixture.ts';

test('spot fixture installs a narrow spot pointing local -Z with separated receiver centers',()=>{
 const source=programmaticSpotFixture(),snap=snapshotTerraProgrammaticScene(source);
 assert.equal(snap.lights.length,1);const spot=snap.lights[0]!;
 assert.equal(spot.kind,'spot');if(spot.kind!=='spot')throw Error('spot missing');
 assert.deepEqual(spot.light.position,[-2.5,0,-14]);assert.deepEqual(spot.light.emissionDirection,[0,0,-1]);
 assert.ok(Math.abs(spot.light.innerConeAngle-.1)<1e-6);assert.ok(Math.abs(spot.light.outerConeAngle-.25)<1e-6);
 const centerAngle=Math.atan2(5,4);assert.ok(centerAngle>.25&&centerAngle<1.2);
 const f=128/Math.tan(.5),left=128+f*(-2.5)/18,right=128+f*(2.5)/18;
 assert.ok(left<97&&left>90&&right>155&&right<165);
});
