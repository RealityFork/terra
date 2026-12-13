import { evaluatePunctualLighting, type LightingVec3, type PunctualLighting } from '../src/terra/lighting/punctual-lighting.ts';

export interface EnabledPunctualLight {
  readonly light: PunctualLighting;
  readonly enabled: boolean;
}
export function directDiffuseContribution(
  light: PunctualLighting,
  point: LightingVec3,
  normalInput: LightingVec3,
  enabled = true,
): [number, number, number] {
  if (!enabled) return [0,0,0];
  const normalLength = Math.hypot(...normalInput);
  if (!(normalLength > 0) || !Number.isFinite(normalLength)) throw new RangeError('normal must have finite non-zero length');
  const normal: LightingVec3 = [normalInput[0]/normalLength,normalInput[1]/normalLength,normalInput[2]/normalLength];
  const result = evaluatePunctualLighting(light,point);
  const lambert = Math.max(0,normal[0]*result.directionToLight[0]+normal[1]*result.directionToLight[1]+normal[2]*result.directionToLight[2]);
  return [result.incidentRgb[0]*lambert,result.incidentRgb[1]*lambert,result.incidentRgb[2]*lambert];
}
export function sumEnabledDirectDiffuse(
  lights: readonly EnabledPunctualLight[],
  point: LightingVec3,
  normal: LightingVec3,
): [number,number,number] {
  const total:[number,number,number]=[0,0,0];
  for(const entry of lights){
    const contribution=directDiffuseContribution(entry.light,point,normal,entry.enabled);
    for(let channel=0;channel<3;channel++) total[channel]+=contribution[channel]!;
  }
  return total;
}

export function runPunctualMultilightInvariants(): string {
  const pointLight:PunctualLighting={type:'point',color:[1,0.6,0.3],intensity:4,position:[0,0,2],range:5};
  const spotLight:PunctualLighting={type:'spot',color:[0.3,0.7,1],intensity:3,position:[2,0,2],emissionDirection:[-1,0,-1],range:6,innerConeAngle:0.1,outerConeAngle:0.7};
  const normal:LightingVec3=[0,0,1], point:LightingVec3=[0,0,0];
  const p=directDiffuseContribution(pointLight,point,normal);
  const s=directDiffuseContribution(spotLight,point,normal);
  const disabled=directDiffuseContribution(pointLight,point,normal,false);
  const both=sumEnabledDirectDiffuse([{light:pointLight,enabled:true},{light:spotLight,enabled:true}],point,normal);
  const spotOnly=sumEnabledDirectDiffuse([{light:pointLight,enabled:false},{light:spotLight,enabled:true}],point,normal);
  const doubled=directDiffuseContribution({...pointLight,intensity:pointLight.intensity*2},point,normal);
  if(!p.some((v)=>v>0)||!s.some((v)=>v>0)) throw new Error('enabled point and spot sources must contribute at the fixture point');
  if(disabled.some((v)=>v!==0)) throw new Error('disabled source must contribute exactly zero');
  for(let i=0;i<3;i++){
    if(Math.abs(spotOnly[i]!-s[i]!)>1e-12) throw new Error('disabling the point source must leave spot contribution unchanged');
    if(Math.abs(both[i]!-(p[i]!+s[i]!))>1e-12) throw new Error('source contributions must sum independently in linear space');
    if(Math.abs(doubled[i]!-2*p[i]!)>1e-12) throw new Error('doubling intensity must double the isolated source contribution');
  }
  return 'PASS · disabled-source independence · linear source sum · intensity scaling';
}
