import {parseGLB} from '../src/terra/gltf/glb.ts';
import {selectedScenesLodFixture} from './terra-public-selected-scenes-lod-fixture.ts';

/** Selected scenes: opaque+blend, opaque+mask, and opaque-only; source geometry unchanged. */
export function publicWorldGiSceneFixture():Uint8Array {
 const parsed=parseGLB(selectedScenesLodFixture());if(!parsed.bin)throw Error('fixture binary unavailable');
 const doc=structuredClone(parsed.json) as Record<string,any>;
 doc.materials[1].alphaMode='BLEND';doc.materials[1].pbrMetallicRoughness.baseColorFactor[3]=.5;
 doc.materials[2].alphaMode='MASK';doc.materials[2].alphaCutoff=.5;
 doc.scenes.push({nodes:[0]});
 const json=new TextEncoder().encode(JSON.stringify(doc)),padded=Math.ceil(json.length/4)*4;
 const bytes=new Uint8Array(28+padded+parsed.bin.length),view=new DataView(bytes.buffer);
 view.setUint32(0,0x46546c67,true);view.setUint32(4,2,true);view.setUint32(8,bytes.length,true);
 view.setUint32(12,padded,true);view.setUint32(16,0x4e4f534a,true);bytes.fill(32,20,20+padded);bytes.set(json,20);
 view.setUint32(20+padded,parsed.bin.length,true);view.setUint32(24+padded,0x004e4942,true);bytes.set(parsed.bin,28+padded);
 return bytes;
}
