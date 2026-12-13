import { parseGLB } from '../src/terra/gltf/glb.ts';
import { buildMorphSkinPntAnimatedGlb } from './support/terra/fixtures/gltf-morph-skin-pnt-animation-fixture.ts';

/** Two overlapping instances sharing a skinned, morphed triangle; swap their depth as a control. */
export function morphPixelPickFixture(swapDepth=false):Uint8Array {
 const source=parseGLB(buildMorphSkinPntAnimatedGlb({normalMap:true}));if(!source.bin)throw Error('Missing BIN');
 const doc=structuredClone(source.json) as Record<string,any>;
 const front=swapDepth ? .3 : 0,back=swapDepth ? 0 : .3;
 // Each mesh and its joint share a translated parent. Mesh-only translation
 // would cancel through inverse mesh/world skin matrices and not separate depth.
 doc.nodes.push({...structuredClone(doc.nodes[0]),skin:1},structuredClone(doc.nodes[1]));
 doc.skins.push({...structuredClone(doc.skins[0]),joints:[3]});
 doc.nodes.push({translation:[0,0,front],children:[0,1]},{translation:[0,0,back],children:[2,3]});
 doc.scenes=[{nodes:[4,5]}];doc.scene=0;
 const bytes=new TextEncoder().encode(JSON.stringify(doc)),padded=Math.ceil(bytes.length/4)*4,bin=new Uint8Array(source.bin);
 const out=new Uint8Array(28+padded+bin.length),view=new DataView(out.buffer);
 view.setUint32(0,0x46546c67,true);view.setUint32(4,2,true);view.setUint32(8,out.length,true);
 view.setUint32(12,padded,true);view.setUint32(16,0x4e4f534a,true);out.fill(32,20,20+padded);out.set(bytes,20);
 view.setUint32(20+padded,bin.length,true);view.setUint32(24+padded,0x004e4942,true);out.set(bin,28+padded);return out;
}
