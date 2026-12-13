import { patchGiShFixture } from './terra-public-patch-gi-sh-fixture.ts';

/** Mirror the one mesh instance; preserve the original geometry and binary payload. */
export function mirroredPatchGiFixture(): Uint8Array {
 const src=patchGiShFixture(),view=new DataView(src.buffer,src.byteOffset,src.byteLength),jsonLength=view.getUint32(12,true);
 const json=JSON.parse(new TextDecoder().decode(src.subarray(20,20+jsonLength)));
 json.nodes[0].scale=[-1,1,1];
 const encoded=new TextEncoder().encode(JSON.stringify(json)),padded=Math.ceil(encoded.length/4)*4;
 const binOffset=20+jsonLength,bin=src.subarray(binOffset),result=new Uint8Array(20+padded+bin.length),out=new DataView(result.buffer);
 out.setUint32(0,0x46546c67,true);out.setUint32(4,2,true);out.setUint32(8,result.length,true);
 out.setUint32(12,padded,true);out.setUint32(16,0x4e4f534a,true);result.fill(32,20,20+padded);
 result.set(encoded,20);result.set(bin,20+padded);return result;
}
