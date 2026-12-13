import {parseStaticSceneGLB} from '../src/terra/gltf/gltf-static-scene.ts';
import {createWorldGiSceneSource} from '../src/terra/gi/world/geometry/world-gi-bvh-scene-adapter.ts';
import {snapshotWorldGiOriginalUvAsync} from '../src/terra/gi/world/geometry/world-gi-original-uv-async.ts';
import {publicSparseMultiTexturedFixture} from './terra-public-sparse-multi-textured-fixture.ts';
const output=document.querySelector<HTMLPreElement>('#result')!,button=document.querySelector<HTMLButtonElement>('#run')!;
button.onclick=()=>{button.disabled=true;output.dataset.state='running';void(async()=>{
 let status='fail',message='';const abort=new AbortController(),timer=setTimeout(()=>abort.abort(),20000);try{
  const scene=parseStaticSceneGLB(publicSparseMultiTexturedFixture(new Uint8Array([1,2,3,4])),undefined,{textureHandling:'external'});
  const indices=new Uint32Array(33000*3);for(let i=0;i<indices.length;i++)indices[i]=i%3;
  const primitive={...scene.primitives[0]!,indices};
  const model=new Float32Array([1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]);
  const source=createWorldGiSceneSource([{primitive,instanceId:0,model,materialId:0,doubleSided:false,alphaMode:'OPAQUE'}]);
  let leases=0,reservations=0;
  const options={signal:abort.signal,sceneGeneration:3,maxBytes:10_000_000,maxBufferBytes:1_000_000,sceneReservedBytes:1024,isCurrent:()=>true,
   retainSource:()=>{leases++;return {release(){leases--;}};},reserve:()=>{reservations++;return {release(){reservations--;}};}};
  const out=await snapshotWorldGiOriginalUvAsync(source,[{geometryId:0,primitive}],options);
  try{if(out.indices.length!==99000||out.geometry[3]!==33000||out.indices[0]!==0||out.indices[1]!==1||out.indices[2]!==2||
     out.uv[0]!==.125||source.geometries[0]!.indices.byteLength!==396000||leases!==1||reservations!==1)
   throw Error('original UV worker snapshot mismatch');}finally{out.release();}
  if(Number(leases)!==0||Number(reservations)!==0)throw Error('lease cleanup failed');
  status='pass';message=JSON.stringify({triangles:33000,sourceRetained:true,leaseReleased:true,worker:'real browser Worker',scope:'original UV/index snapshot; no GPU or Sponza'});
 }catch(e){message=String(e instanceof Error?e.stack??e.message:e);}
 finally{clearTimeout(timer);output.dataset.state=status;output.textContent=status.toUpperCase()+': '+message;button.disabled=false;}
})();};
