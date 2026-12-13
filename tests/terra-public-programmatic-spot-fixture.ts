import { Node, type TerraProgrammaticSceneInput } from '../src/terra/index.ts';
import { lodGiFixture } from './terra-public-lod-gi-fixture.ts';

/** Shared source geometry with a single authored spot, initially aimed at the left receiver. */
export function programmaticSpotFixture():TerraProgrammaticSceneInput {
 const source=lodGiFixture(false);
 const light=new Node('spot',new Float32Array([1,0,0,0,0,1,0,0,0,0,1,0,-2.5,0,-14,1]));
 return {...source,roots:[...source.roots,light],lights:[{node:light,kind:'spot',color:[1,.6,.25],intensity:30,innerConeAngle:.1,outerConeAngle:.25}]};
}
