import { createTerraVfxPlayer, type TerraVfxLayer, type TerraVfxRecipe } from '@realityfork/terra/vfx';
import type { Impact } from './simulation.ts';

const fade = [[0,0],[.10,1],[.42,.54],[1,0]] as const;
const growth = [[0,.5],[.23,1.1],[1,1.8]] as const;
const recipes: Record<Impact['kind'], TerraVfxRecipe> = {
  charge: { version: 1, layers: [
    { shape:'ground', frames:['ring'], duration:.44, size:[2.5,2.5,1], offset:[0,.08,0],
      scale:[[0,.4],[.30,1.3],[1,2.05]], opacity:fade, tint:[.30,.75,1,.83] },
    { shape:'ground', frames:['dust'], duration:.59, delay:.04, size:[2.25,2.25,1], offset:[0,.07,0],
      scale:growth, opacity:fade, tint:[.98,.67,.39,.57] },
  ] },
  hit: { version: 1, layers: [
    { shape:'ground', frames:['dust'], duration:.45, size:[1.85,1.85,1], offset:[0,.07,0],
      opacity:fade, scale:growth, tint:[1,.70,.32,.55] },
    { shape:'billboard', frames:['spark'], duration:.23, delay:.025, size:[.43,.43,1], offset:[0,.32,0],
      velocity:[0,.85,0], scale:[[0,.62],[.27,1.18],[1,.15]], opacity:fade,
      tint:[1,.89,.55,.8], count:3, orbit:{radius:.40,radiansPerSecond:3.2} },
  ] },
  break: { version: 1, layers: [
    { shape:'ground', frames:['dust'], duration:.62, size:[2.9,2.9,1], offset:[0,.09,0],
      opacity:fade, scale:growth, tint:[1,.78,.39,.80] },
  ] },
  shard: { version: 1, layers: [] },
};

function splinters(count: number, radius: number, scale: number, salt: number): TerraVfxLayer[] {
  return Array.from({length:count},(_,i) => {
    const angle = i * 2.39996 + salt;
    const speed = radius * (.62 + ((i*17)%9)/16);
    return {
      shape:'billboard', frames:['chip'], duration:.25+(i%4)*.077, delay:(i%3)*.023,
      size:[scale*(.7+(i%4)*.17),scale*1.12,1], offset:[0,.15+(i%5)*.11,0],
      velocity:[Math.cos(angle)*speed, .26+(i%5)*.97, Math.sin(angle)*speed],
      opacity:[[0,.9],[.58,.8],[1,0]], scale:[[0,.9],[.38,1],[1,.35]],
      tint: salt ? [1,.69,.34,.68] : [.90,.74,.57,.55],
    };
  });
}
recipes.break = { version:1, layers:[...recipes.break.layers,...splinters(12,3.8,.18,.67)] };
recipes.shard = { version:1, layers:splinters(6,2.2,.11,0) };

function makeTexture(
  device: GPUDevice, label: string,
  sample: (x: number,y: number,r: number) => number,
): GPUTexture {
  const width=64, pixels=new Uint8Array(width*width*4);
  for (let y=0;y<width;y++) for(let x=0;x<width;x++) {
    const px=(x+.5)/width*2-1, py=(y+.5)/width*2-1, at=(y*width+x)*4;
    const a=Math.round(255*Math.max(0,Math.min(1,sample(px,py,Math.hypot(px,py)))));
    pixels.set([255,255,255,a],at);
  }
  const texture=device.createTexture({ label, size:[width,width], format:'rgba8unorm',
    usage:GPUTextureUsage.TEXTURE_BINDING|GPUTextureUsage.COPY_DST });
  device.queue.writeTexture({texture},pixels,{bytesPerRow:width*4},[width,width]);
  return texture;
}

const exp = (v: number) => Math.exp(-v*v);
export function createEffects(device: GPUDevice) {
  const textures = new Map([
    ['ring',makeTexture(device,'Shield ripple',(x,y,r)=>{
      const angle=Math.atan2(y,x);
      return exp((r-.69-.035*Math.sin(angle*8))/.064)*(.63+.34*Math.sin(angle*6+r*13)**2)
        + .23*exp((r-.61)/.15)*Math.max(0,1-r);
    })],
    ['dust',makeTexture(device,'Stone dust',(x,y,r)=>Math.max(0,1-r)**1.4*
      (.38+.44*Math.sin(x*13+y*7)*Math.sin(y*12-x*7)+.2*Math.cos(x*31-y*26)))],
    ['spark',makeTexture(device,'Impact spark',(x,y,r)=>.7*exp(r*4)+.7*exp(x*18)*exp(y*2.7)+.36*exp(y*23)*exp(x*3.1))],
    ['chip',makeTexture(device,'Wood and stone splinter',(x,y,r)=> {
      const edge=Math.abs(x*.85+y*.39)+Math.abs(y*.68-x*.47)*1.5;
      return Math.max(0,Math.min(1,(.70-edge)*14))*(.55+.45*(1-r));
    })],
  ]);
  const player = createTerraVfxPlayer({ recipes, textures, capacity:112, maxDraws:320 });
  return {
    player,
    impact({kind,x,y,z,yaw,size}: Impact) { player.spawn(kind,{position:[x,y,z],size,angle:yaw}); },
    dispose() { player.clear(); for(const texture of textures.values()) texture.destroy(); },
  };
}
