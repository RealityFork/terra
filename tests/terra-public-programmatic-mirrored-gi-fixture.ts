import { Node, type TerraProgrammaticSceneInput } from '../src/terra/index.ts';
import { programmaticGiSample } from './support/terra/fixtures/programmatic-gi-sample.ts';

/** A shared positive/negative parent for both surfaces; light remains independently positioned. */
export function programmaticMirroredGiFixture(mirrored=false): TerraProgrammaticSceneInput {
 const input=programmaticGiSample();
 const parent=new Node('GI parent',new Float32Array([mirrored?-1:1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]));
 parent.add(input.roots[0]!).add(input.roots[1]!);
 return {...input,roots:[parent,input.roots[2]!]};
}
