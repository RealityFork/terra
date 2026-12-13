import {cameraAt} from './scene';

export const ORBS_PER_VOLLEY=3;
export const ORB_LIFETIME=2.8;
export const MAX_ORBS=ORBS_PER_VOLLEY*Math.ceil(ORB_LIFETIME);
export const ORB_RADIUS=.55;
export const ORB_LIGHT_RANGE=24;
export const ORB_LIGHT_INTENSITY=105;
export type Orb={position:[number,number,number];rgb:[number,number,number];color:number;intensity:number;birth:number;lane:number};
const COLORS=[
 {color:0x50dcff,rgb:[80/255,220/255,1] as [number,number,number]},
 {color:0xff69b4,rgb:[1,105/255,180/255] as [number,number,number]},
 {color:0xffc45a,rgb:[1,196/255,90/255] as [number,number,number]},
];

/** Deterministic ballistic paths shared by all renderers. One volley per real second. */
export function projectilesAt(seconds:number,cameraTimeScale=1):Orb[]{
 if(!Number.isFinite(seconds)||seconds<0)return [];
 const orbs:Orb[]=[];
 const first=Math.max(0,Math.floor(seconds-ORB_LIFETIME)+1),last=Math.floor(seconds);
 for(let birth=first;birth<=last;birth++){
  const age=seconds-birth;if(age>=ORB_LIFETIME)continue;
  const launch=cameraAt(birth*cameraTimeScale),f=launch.forward;
  const length=Math.hypot(f[0],f[2])||1;
  const right:[number,number,number]=[-f[2]/length,0,f[0]/length];
  for(let lane=0;lane<ORBS_PER_VOLLEY;lane++){
   const side=(lane-1)*.42+.08*Math.sin(birth*2.4+lane*1.7);
   const lift=[.21,-.08,.16][lane]+.06*Math.cos(birth*1.3+lane);
   const d:[number,number,number]=[f[0]+right[0]*side,f[1]+lift,f[2]+right[2]*side];
   const inv=1/Math.hypot(...d);for(let j=0;j<3;j++)d[j]*=inv;
   const pos:[number,number,number]=[
    launch.eye[0]+f[0]*2.8+d[0]*39*age,
    launch.eye[1]+f[1]*2.8+d[1]*39*age,
    launch.eye[2]+f[2]*2.8+d[2]*39*age,
   ];
   const fade=Math.min(1,Math.max(0,(ORB_LIFETIME-age)/.35));
   orbs.push({position:pos,...COLORS[lane],intensity:ORB_LIGHT_INTENSITY*fade,birth,lane});
  }
 }
 return orbs;
}

/** Compact shared UV sphere for Terra and Three; Pixi uses its native sphere geometry. */
export function makeOrbGeometry(rings=10,segments=16){
 const positions:number[]=[],indices:number[]=[];
 for(let y=0;y<=rings;y++){
  const theta=Math.PI*y/rings,sy=Math.cos(theta),r=Math.sin(theta);
  for(let x=0;x<=segments;x++){const phi=2*Math.PI*x/segments;positions.push(r*Math.cos(phi),sy,r*Math.sin(phi));}
 }
 for(let y=0;y<rings;y++)for(let x=0;x<segments;x++){
  const a=y*(segments+1)+x,b=a+segments+1;indices.push(a,b,a+1,a+1,b,b+1);
 }
 return {positions:new Float32Array(positions),indices:new Uint16Array(indices)};
}
