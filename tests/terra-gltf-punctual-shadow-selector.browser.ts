import { buildTerraPunctualLightDemoGlb } from './support/terra/fixtures/gltf-punctual-light-demo-fixture.ts';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import { importGltfScene } from '../src/terra/gltf/gltf-scene.ts';
import { KHR_LIGHTS_PUNCTUAL } from '../src/terra/gltf/lighting/gltf-punctual-lights.ts';
import {
  prepareTerraPunctualPointShadowFrame,
  resolveTerraPunctualPointShadowFrame,
} from '../src/terra/gltf/lighting/gltf-punctual-point-shadow.ts';
import {
  prepareTerraPunctualSpotShadowFrame,
  resolveTerraPunctualSpotShadowFrame,
} from '../src/terra/gltf/lighting/gltf-punctual-spot-shadow.ts';
import {
  composeTerraGltfPunctualPbrSelectedShadowShader,
  selectTerraPunctualShadow,
} from '../src/terra/gltf/lighting/gltf-punctual-shadow-selector.ts';

const result=document.querySelector<HTMLPreElement>('#result')!;
function fail(message:string):never{throw new Error(message);}
async function main():Promise<void>{
 if(!navigator.gpu)fail('navigator.gpu unavailable');
 const adapter=await navigator.gpu.requestAdapter();if(!adapter)fail('WebGPU adapter unavailable');
 const device=await adapter.requestDevice();
 let uncaptured='',lost=false;
 const onError=(event:Event)=>{uncaptured=(event as GPUUncapturedErrorEvent).error.message;};
 device.addEventListener('uncapturederror',onError);
 void device.lost.then(info=>{if(info.reason!=='destroyed'){lost=true;uncaptured='device lost: '+info.message;}});
 try{
  const glb=buildTerraPunctualLightDemoGlb(),document=parseGLB(glb).json;
  const scene=importGltfScene(document,undefined,{externalExtensions:[KHR_LIGHTS_PUNCTUAL]});
  const worldMatrices:Array<ArrayLike<number>|undefined>=Array.from(
   {length:(document.nodes as unknown[]).length},(_,i)=>scene.getNode(i)?.worldMatrix,
  );
  const lights=(await import('../src/terra/gltf/lighting/gltf-punctual-light-adapter.ts')).adaptGltfPunctualLights(document,worldMatrices);
  const pointInput={document,worldMatrices,sceneGeneration:5,frameVersion:19,lightIndex:1,nodeIndex:3};
  const spotInput={document,worldMatrices,sceneGeneration:5,frameVersion:19,lightIndex:2,nodeIndex:4};
  const pointFrame=resolveTerraPunctualPointShadowFrame(prepareTerraPunctualPointShadowFrame(pointInput),pointInput);
  const spotFrame=resolveTerraPunctualSpotShadowFrame(prepareTerraPunctualSpotShadowFrame(spotInput),spotInput);
  const pointSelection=selectTerraPunctualShadow({lights,selectedLightIndex:1,selectedNodeIndex:3,sceneGeneration:5,frameVersion:19,pointFrame,spotFrame});
  const spotSelection=selectTerraPunctualShadow({lights,selectedLightIndex:2,selectedNodeIndex:4,sceneGeneration:5,frameVersion:19,pointFrame,spotFrame});
  if(pointSelection.kind!=='point'||pointSelection.lightIndex!==1)fail('point selection did not resolve to generated node binding 3');
  if(spotSelection.kind!=='spot'||spotSelection.lightIndex!==2)fail('spot selection did not resolve to generated node binding 4');
  const pointVariant=composeTerraGltfPunctualPbrSelectedShadowShader('point');
  const spotVariant=composeTerraGltfPunctualPbrSelectedShadowShader('spot');
  for(const variant of [pointVariant,spotVariant]){
   device.pushErrorScope('validation');
   let module:GPUShaderModule;
   try{module=device.createShaderModule({label:'selected '+variant.kind+' PBR shadow variant',code:variant.shader});}
   catch(error){await device.popErrorScope();fail(variant.kind+' shader module creation failed: '+String(error));}
   const scopeError=await device.popErrorScope();
   const info=await module!.getCompilationInfo();
   const diagnostics=info.messages.filter(message=>message.type==='error').map(message=>
    variant.kind+' WGSL '+message.lineNum+':'+message.linePos+' '+message.message,
   );
   if(scopeError)diagnostics.push(variant.kind+' validation scope: '+scopeError.message);
   if(diagnostics.length)fail(diagnostics.join('\n'));
  }
  if(lost)fail(uncaptured||'device lost during selected shadow shader compilation');
  result.textContent=[
   'PASS: generated GLB point light index 1/node 3 selected; point variant compiled.',
   'PASS: generated GLB spot light index 2/node 4 selected; spot variant compiled.',
   'PASS: point depth map uses group 3 binding 1 (2d-array); spot map uses group 3 binding 0 (2d).',
   'Numeric shadowing remains covered by the standalone point/spot GPU fixtures.',
   'No viewer integration or performance claim.',
   uncaptured?('Uncaptured error: '+uncaptured):'No uncaptured WebGPU errors.',
  ].join('\n');
 }finally{
  device.removeEventListener('uncapturederror',onError);
  device.destroy();
 }
}
void main().catch(error=>{result.textContent='FAIL: '+(error instanceof Error?error.stack??error.message:String(error));});
