import { seeded } from './scenery.ts';

type Stamp = (paint: OffscreenCanvasRenderingContext2D)=>void;

function wrapStamp(paint: OffscreenCanvasRenderingContext2D, x: number, y: number, angle: number, radius: number, stamp: Stamp) {
  const size = paint.canvas.width;
  const columns = [0], rows = [0];
  if (x<radius) columns.push(size);
  if (x>size-radius) columns.push(-size);
  if (y<radius) rows.push(size);
  if (y>size-radius) rows.push(-size);
  for (const dx of columns) for (const dy of rows) {
    paint.save();
    paint.translate(x+dx,y+dy);
    paint.rotate(angle);
    stamp(paint);
    paint.restore();
  }
}

export function createWinterFoliage(device: GPUDevice) {
  const size = 512;
  const levels = Math.floor(Math.log2(size))+1;
  const canvas = new OffscreenCanvas(size,size);
  const paint = canvas.getContext('2d')!;
  const random = seeded(914278);
  paint.fillStyle = '#081713';
  paint.fillRect(0,0,size,size);
  for (let i=0;i<1750;i++) {
    const x = random()*size,y = random()*size;
    const length = 3+random()*random()*24, width = length*(.176+.36*random());
    const frost = random()>.85;
    const pigment = random();
    const green = 18+Math.round(37*pigment);
    const r = Math.round(green*.46), b = Math.round(green*.65+9);
    const angle = random()*Math.PI*2;
    wrapStamp(paint,x,y,angle,length+width,ctx=>{
      const bright = frost ? 'rgb(132,156,168)' : `rgb(${r+13},${green+24},${b+18})`;
      const gradient = ctx.createLinearGradient(0,-width,0,width);
      gradient.addColorStop(0,frost ? 'rgb(73,96,111)' : `rgb(${r},${green},${b})`);
      gradient.addColorStop(.37,bright);
      gradient.addColorStop(.53,frost ? 'rgb(98,121,132)' : `rgb(${r+3},${green+9},${b+4})`);
      gradient.addColorStop(1,'rgb(8,21,17)');
      ctx.fillStyle = gradient;
      ctx.beginPath();
      ctx.moveTo(-length,0);
      ctx.quadraticCurveTo(-length*.27,-width*.98,length*.93,-width*.16);
      ctx.quadraticCurveTo(length*.21,width*1.17,-length,0);
      ctx.fill();
    });
  }
  for (let i=0;i<58;i++) {
    const x = size*random(),y = size*random();
    const radius = 1.2+random()*random()*5.1;
    const berry = i%5===0;
    wrapStamp(paint,x,y,0,radius*2,ctx=>{
      const gradient = ctx.createRadialGradient(-radius*.28,-radius*.3,0,0,0,radius);
      gradient.addColorStop(0,berry?'rgb(154,54,56)':'rgb(168,190,202)');
      gradient.addColorStop(.61,berry?'rgb(80,20,28)':'rgb(108,136,155)');
      gradient.addColorStop(1,berry?'rgba(52,12,19,0)':'rgba(66,91,123,0)');
      ctx.fillStyle = gradient;
      ctx.fillRect(-radius,-radius,radius*2,radius*2);
    });
  }
  const snowMask = new OffscreenCanvas(size,size);
  const snow = snowMask.getContext('2d')!;
  for (let i=0;i<116;i++) {
    const x = random()*size, y = random()*size;
    const radius = 5+random()*random()*18;
    const count = 2+Math.floor(random()*4);
    const angle = random()*Math.PI*2;
    for (let part=0;part<count;part++) {
      const spread = part*radius*.34;
      const shiftX = spread*Math.cos(angle)+random()*5;
      const shiftY = spread*Math.sin(angle)+random()*5;
      const width = radius*(1-part*.12);
      const height = width*(.53+.38*random());
      wrapStamp(snow,(x+shiftX)%size,(y+shiftY)%size,angle,width*1.04,ctx=>{
        ctx.scale(width,height);
        const mound = ctx.createRadialGradient(0,0,.13,0,0,1);
        mound.addColorStop(0,'rgba(255,255,255,.98)');
        mound.addColorStop(.38,'rgba(255,255,255,.86)');
        mound.addColorStop(.68,'rgba(255,255,255,.56)');
        mound.addColorStop(.91,'rgba(255,255,255,.08)');
        mound.addColorStop(1,'rgba(255,255,255,0)');
        ctx.fillStyle = mound;
        ctx.fillRect(-1,-1,2,2);
      });
    }
  }
  const texture = device.createTexture({
    label:'Frostgarden evergreen needles and snow coverage',
    size:[size,size], mipLevelCount:levels, format:'rgba8unorm',
    usage:GPUTextureUsage.TEXTURE_BINDING|GPUTextureUsage.COPY_DST,
  });
  const downsample = new OffscreenCanvas(size,size).getContext('2d')!;
  downsample.imageSmoothingQuality = 'high';
  for (let level=0;level<levels;level++) {
    const dimension = size>>level;
    downsample.drawImage(canvas,0,0,dimension,dimension);
    const material = downsample.getImageData(0,0,dimension,dimension).data;
    downsample.clearRect(0,0,dimension,dimension);
    downsample.drawImage(snowMask,0,0,dimension,dimension);
    const coverage = downsample.getImageData(0,0,dimension,dimension).data;
    for (let pixel=3;pixel<material.length;pixel+=4) material[pixel] = coverage[pixel]!;
    device.queue.writeTexture({texture,mipLevel:level},material,
      {bytesPerRow:dimension*4},[dimension,dimension]);
  }
  return {texture, byteLength:Math.floor(size*size*16/3)};
}
