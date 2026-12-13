import { parseGLB } from '../src/terra/gltf/glb.ts';
import { buildTerraStaticRendererEmissiveFixture } from './terra-static-glb-renderer-emissive-strength-fixture.ts';

/** Same HDR emissive marker, with optional MASK material excluded from GI. */
export function hdrGiMarker(mask:boolean):Uint8Array {
  const parsed=parseGLB(buildTerraStaticRendererEmissiveFixture({emissiveFactor:[.25,.5,1],strength:4,required:true,baseColor:[0,0,0,1]}));
  if(!parsed.bin)throw new Error('Missing marker binary');
  const doc=structuredClone(parsed.json) as Record<string,any>;
  if(mask){doc.materials[0].alphaMode='MASK';doc.materials[0].alphaCutoff=.5;}
  const json=new TextEncoder().encode(JSON.stringify(doc)),padded=Math.ceil(json.length/4)*4,bin=new Uint8Array(parsed.bin);
  const out=new Uint8Array(28+padded+bin.length),view=new DataView(out.buffer);
  view.setUint32(0,0x46546c67,true);view.setUint32(4,2,true);view.setUint32(8,out.length,true);
  view.setUint32(12,padded,true);view.setUint32(16,0x4e4f534a,true);out.fill(32,20,20+padded);out.set(json,20);
  view.setUint32(20+padded,bin.length,true);view.setUint32(24+padded,0x004e4942,true);out.set(bin,28+padded);
  return out;
}

/** Conservative inverse interval: ±1.5 encoded bytes for readback/rounding. */
export function invertHdrByte(byte:number) {
  if(!Number.isInteger(byte)||byte<0||byte>230)throw new RangeError('pixel too close to saturation for stable HDR inversion');
  const inverse=(encoded:number)=>{
    const c=Math.max(0,Math.min(1,encoded/255));
    const mapped=c<=0.04045?c/12.92:((c+0.055)/1.055)**2.4;
    return mapped/(1-mapped);
  };
  const value=inverse(byte),low=inverse(byte-1.5),high=inverse(byte+1.5);
  return {value,error:Math.max(value-low,high-value)};
}
