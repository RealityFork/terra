import { createTerraPbrMaterial, type TerraProgrammaticMesh } from '@realityfork/terra/render';
import { box, part, sphere, surface, type Part, type V3 } from '../common.ts';
import { exhibitBytes as loadGateAsset, galleryTexture } from '../exhibit.ts';
import { heightAt } from './layout.ts';

const stone = [surface([.16,.19,.21], .92), surface([.20,.22,.24], .90), surface([.24,.25,.26], .88),
  surface([.18,.21,.24], .91), surface([.27,.26,.22], .91)];
const ash = surface([.075,.095,.11], .95);
const blackIron = surface([.057,.074,.082], .52, .4);
const wood = [surface([.20,.082,.030],.86), surface([.30,.14,.056],.82), surface([.36,.19,.082],.81)];
const gold = surface([.50,.26,.061], .53,.36);
const heroBlue = surface([.036,.19,.27], .8);
const ember = surface([.85,.25,.032], .37, 0, [1,.44,.09]);
const cyan = surface([.073,.48,.65], .58, 0, [.063,.37,.65]);
function landscapeMesh(): TerraProgrammaticMesh {
  const cells=56, side=112, stride=cells+1;
  const positions=new Float32Array(stride*stride*3);
  const normals=new Float32Array(positions.length);
  const tangents=new Float32Array(stride*stride*4);
  const texcoords=new Float32Array(stride*stride*2);
  const indices=new Uint32Array(cells*cells*6);
  const height=(x:number,z:number)=>{
    const relief=Math.min(1,Math.max(0,Math.abs(x)-14,-z-14,z-22)*.085);
    return -.59+relief*(.42+.48*Math.sin(x*.25+z*.15)+.39*Math.cos(z*.24-x*.16)+.16*Math.sin(z*.41+x*.44));
  };
  let index=0;
  for(let z=0;z<=cells;z++) for(let x=0;x<=cells;x++) {
    const wx=(x/cells-.5)*side, wz=(z/cells-.5)*side-2;
    const i=z*stride+x, y=height(wx,wz);
    const dx=(height(wx+.1,wz)-height(wx-.1,wz))*5;
    const dz=(height(wx,wz+.1)-height(wx,wz-.1))*5;
    const length=Math.hypot(dx,1,dz), tangent=Math.hypot(1,dx);
    positions.set([wx,y,wz],i*3);
    normals.set([-dx/length,1/length,-dz/length],i*3);
    tangents.set([1/tangent,dx/tangent,0,-1],i*4);
    texcoords.set([wx*.22,wz*.22],i*2);
    if(x<cells&&z<cells){
      indices.set([i,i+stride,i+1,i+1,i+stride,i+stride+1],index);
      index+=6;
    }
  }
  return {positions,normals,tangents,texcoords,indices};
}

export const ridge: readonly { position: V3; scale: V3; yaw: number }[] = [
  {position:[-20,-.30,13],scale:[1.30,1.4,1.20],yaw:.37},
  {position:[-21,-.21,4],scale:[1.59,1.75,1.46],yaw:-.55},
  {position:[-22,-.25,-7.4],scale:[1.89,2.22,1.53],yaw:.29},
  {position:[-20,-.1,-16.7],scale:[1.45,2.70,1.51],yaw:-.48},
  {position:[-13,-.17,-20.8],scale:[1.66,2.93,1.63],yaw:.11},
  {position:[-4.9,-.22,-23.1],scale:[1.28,2.39,1.50],yaw:-.3},
  {position:[5.4,-.16,-22.2],scale:[1.70,2.81,1.57],yaw:.9},
  {position:[15.8,-.16,-19.1],scale:[1.83,3.03,1.8],yaw:.24},
  {position:[21.7,.04,-11.6],scale:[1.87,2.73,1.89],yaw:.75},
  {position:[22.2,-.07,-1.1],scale:[1.6,2.07,1.36],yaw:-.63},
  {position:[20.5,-.21,8.8],scale:[1.32,1.63,1.23],yaw:.36},
  {position:[19.8,-.31,16.2],scale:[1.21,1.33,1.17],yaw:-.22},
];

function slabMesh(w: number, z0: number, z1: number): TerraProgrammaticMesh {
  const y0 = heightAt(z0), y1 = heightAt(z1);
  const d = (y1 - y0) / (z1 - z0);
  const scale = 1 / Math.hypot(1, d);
  return {
    positions: new Float32Array([-w/2,y0,z0, w/2,y0,z0, -w/2,y1,z1, w/2,y1,z1]),
    normals: new Float32Array([0,scale,-d*scale, 0,scale,-d*scale, 0,scale,-d*scale, 0,scale,-d*scale]),
    tangents: new Float32Array([1,0,0,-1, 1,0,0,-1, 1,0,0,-1, 1,0,0,-1]),
    texcoords: new Float32Array([0,z0/2.65, w/2.65,z0/2.65, 0,z1/2.65, w/2.65,z1/2.65]),
    indices: new Uint32Array([0,2,1,1,2,3]),
  };
}

export async function arenaParts(): Promise<Part[]> {
  const [base,normal,ground]=await Promise.all([
    galleryTexture('stone-base.jpg',768,loadGateAsset),galleryTexture('stone-normal.jpg',768,loadGateAsset),
    galleryTexture('meadow-base.jpg',192,loadGateAsset),
  ]);
  const floor = createTerraPbrMaterial({
    baseColorFactor: [.52,.53,.49,1], roughnessFactor: .89,
    textures: { baseColor: base!, normal:normal! }, normalScale: .60,
  });
  const parts: Part[] = [];
  const add = (material: Part['material'], p: V3, size: V3, yaw = 0, pitch = 0, roll = 0) =>
    parts.push(part(box, material, p, size, yaw, pitch, roll));
  let state = 0x36a56a2;
  const random = () => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 0x100000000;
  };
  const block = () => stone[Math.floor(random() * stone.length)]!;
  const stonework = (x: number, z: number, width: number, rows: number, axis: 'x' | 'z', start = 0) => {
    const blockCount = Math.ceil(width / 1.15);
    const span = width / blockCount;
    for (let row = 0; row < rows; row++) {
      const y = start + row * .44 + .17;
      for (let i = 0; i < blockCount; i++) {
        const offset = (i + .5) * span - width * .5;
        const a = random() * .07 - .035;
        add(block(), [x + (axis === 'x' ? offset : a), y + a, z + (axis === 'z' ? offset : a)],
          axis === 'x' ? [span - .034,.42,.92 + random()*.13] : [.92+random()*.13,.42,span-.034],
          a, a * .65);
      }
    }
  };
  for (const [a,b] of [[-12.8,5],[5,17.5],[17.5,20]] as const) parts.push(part(slabMesh(28, a,b), floor, [0,0,0], [1,1,1]));
  add(ash, [0,-.35,1], [33,.65,35]);
  const landscape=createTerraPbrMaterial({
    baseColorFactor:[.38,.46,.37,1],roughnessFactor:.97,textures:{baseColor:ground},
  });
  parts.push(part(landscapeMesh(),landscape,[0,0,0],[1,1,1]));
  parts.push(part(slabMesh(7.6,17.5,24.3),floor,[0,-.025,0],[1,1,1]));

  // Gatehouse silhouette and layered masonry across the north wall.
  stonework(-8.4,-12.7,11.7,5,'x'); stonework(8.4,-12.7,11.7,5,'x');
  for (const sign of [-1,1]) {
    const x = sign * 3.43;
    for (let row = 0; row < 9; row++) {
      const inset = row > 5 ? -.018 : 0;
      add(block(),[x,.2+row*.44,-12.55],[1.72+inset,.43,1.95],random()*.075-.037);
    }
    add(ash,[x,.25,-12.45],[2.13,.44,2.35]);
    add(gold,[x,3.28,-11.52],[.18,.08,.07]);
    add(heroBlue,[x,2.38,-11.50],[.82,1.38,.055]);
    add(gold,[x,1.70,-11.46],[.82,.055,.055]);
    add(blackIron,[x,2.27,-11.44],[.19,.18,.06],0,0,Math.PI/4);
    add(stone[1]!,[x,4.22,-12.55],[2.12,.32,2.29]);
    for (const a of [-.68,.68]) for (const b of [-.75,.75]) {
      add(block(),[x+a,4.55,-12.55+b],[.45,.43,.49]);
    }
    // Low side parapets keep the action visible. The breaks are the east and west entries.
    stonework(sign*13.6,-6.7,10.9,2,'z');
    stonework(sign*13.6,10.8,8.25,1,'z', .14);
    for (const z of [-11.3,-3.5,6.6,16.6]) {
      add(stone[0]!,[sign*13.6,.56+heightAt(z),z],[1.34,1.12,1.36]);
      add(block(),[sign*13.6,1.22+heightAt(z),z],[1.5,.2,1.49]);
    }
    for (let c = 0; c < 6; c++) {
      const tx = sign * (4.95+c*1.46);
      add(block(),[tx,2.22,-12.7],[1.43,.18,1.22]);
      add(block(),[tx,2.5,-12.7],[.69,.43,1.12]);
    }
    for (let i = 0; i < 7; i++) {
      const xSide = sign * (14.45+random()*1.4);
      const z = -10+random()*26;
      const h = .13+random()*.46;
      add(block(),[xSide,h*.28-.18,z],[.5+random()*1.4,h,.5+random()*1.4],random()*3,.24,random()*.22);
    }
  }
  add(ash,[0,3.50,-12.60],[5.5,.55,1.85]);
  add(stone[2]!,[0,3.80,-12.6],[5.42,.17,2.08]);
  for (let i = 0; i < 13; i++) {
    const x = (i-6)*.395;
    add(wood[i % wood.length]!,[x,1.60,-12.74],[.372,3.1,.29]);
  }
  for (const y of [.74,2.39]) add(blackIron,[0,y,-12.53],[5.4,.15,.14]);
  for (const sign of [-1,1]) {
    add(blackIron,[sign*1.29,1.48,-12.50],[.14,2.29,.15],0,0,sign*.9);
    add(blackIron,[sign*3.04,1.48,-11.82],[.14,.22,.32]);
    parts.push(part(sphere,ember,[sign*3.04,1.69,-11.57],[.23,.37,.23]));
  }
  add(gold,[0,3.50,-11.56],[.47,.47,.12],0,0,Math.PI/4);
  add(cyan,[0,3.50,-11.47],[.24,.24,.13],0,0,Math.PI/4);

  for (const side of [-1,1]) {
    for (const z of [-8,-4,0,4,8,12,16]) {
      const y = heightAt(z) + .02;
      const x = side * (4.5 + Math.min(1.0, Math.max(0,(z+4)*.07)));
      add(stone[2]!,[x,y,z],[.12,.036,1.45],side*.05,.035);
      add(gold,[x,y+.009,z+.73],[.16,.036,.19],Math.PI/4,.035);
    }
    for (const z of [-8.8,1.4,12.25]) {
      const x = side * 12.65;
      const y = heightAt(z);
      add(blackIron,[x,y+.21,z],[.73,.42,.73],.79);
      add(gold,[x,y+.46,z],[.64,.12,.64],.79);
      parts.push(part(sphere,ember,[x,y+.58,z],[.26,.42,.26]));
    }
  }
  add(gold,[0,.026,-10.72],[5.97,.035,.11]);
  for (let i = 0; i < 12; i++) add(gold,[(i-5.5)*.43,.027,-10.45],[.056,.039,.34],-.55);
  return parts;
}

export function crateParts(): Part[] {
  return [
    part(box,wood[1]!,[0,.41,0],[.83,.82,.83]),
    ...[-1,1].flatMap(sign => [
      part(box,wood[2]!,[sign*.38,.43,.427],[.13,.87,.09]),
      part(box,wood[0]!,[sign*.38,.43,-.427],[.13,.87,.09]),
      part(box,wood[0]!,[0,.43,sign*.445],[.11,.87,.09],0,0,sign*.76),
    ]),
    part(box,blackIron,[0,.72,0],[.94,.085,.92]),
    part(box,blackIron,[0,.16,0],[.94,.085,.92]),
  ];
}

export function cartParts(): Part[] {
  const result = [
    part(box,wood[1]!,[0,.49,0],[1.33,.23,1.68]),
    part(box,blackIron,[0,.31,0],[1.73,.10,.13]),
    part(box,blackIron,[0,.48,0.72],[1.43,.17,.11]),
  ];
  for (const x of [-.73,.73]) {
    result.push(part(box,wood[2]!,[x,.73,0],[.15,.47,1.65],0,0,-Math.sign(x)*.12));
    result.push(part(box,wood[0]!,[x*.57,.34,1.0],[.11,.11,1.37],0,-.145));
    for (let i=0;i<8;i++) {
      const angle=i*Math.PI/4;
      result.push(part(box,blackIron,[x*1.08,.40+Math.sin(angle)*.29,Math.cos(angle)*.29],
        [.15,.27,.105],0,angle));
    }
    for (let i=0;i<3;i++) result.push(part(box,wood[2]!,[x*1.08,.40,0],[.10,.58,.064],0,i*Math.PI/3));
    result.push(part(box,gold,[x*1.09,.40,0],[.19,.18,.18]));
  }
  return result;
}

export function markerParts(): Part[] {
  const marker = surface([.048,.56,.91], .45, .2, [.06,.51,1]);
  return [
    part(box,marker,[-.24,.02,.87],[.10,.031,.52],.62),
    part(box,marker,[.24,.02,.87],[.10,.031,.52],-.62),
    part(box,marker,[0,.02,.94],[.105,.03,.25]),
  ];
}
