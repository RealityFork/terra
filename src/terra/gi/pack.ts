export interface RectRequest {id:string;width:number;height:number;}
export interface PackedRect extends RectRequest {bank:number;x:number;y:number;}
type Rect={x:number;y:number;width:number;height:number};
const contains=(a:Rect,b:Rect)=>b.x>=a.x&&b.y>=a.y&&b.x+b.width<=a.x+a.width&&b.y+b.height<=a.y+a.height;
const overlaps=(a:Rect,b:Rect)=>a.x<b.x+b.width&&a.x+a.width>b.x&&a.y<b.y+b.height&&a.y+a.height>b.y;
/** MaxRects best-short-side fit. Rect sizes include gutters. All seven texture
 * array layers of a bank share these coordinates; no texture upload is done. */
export function packAtlasRects(requests:readonly RectRequest[],size=1024):{bankCount:number;rectangles:PackedRect[]}{
 if(!Number.isSafeInteger(size)||size<1)throw new RangeError('invalid atlas size');
 const ids=new Set<string>();
 for(const r of requests){if(!r.id||ids.has(r.id)||!Number.isSafeInteger(r.width)||!Number.isSafeInteger(r.height)||
  r.width<1||r.height<1||r.width>size||r.height>size)throw new RangeError('invalid atlas rectangle');ids.add(r.id);}
 const banks:Rect[][]=[],placed:PackedRect[]=[];
 const sorted=[...requests].sort((a,b)=>Math.max(b.width,b.height)-Math.max(a.width,a.height)||b.width*b.height-a.width*a.height||a.id.localeCompare(b.id));
 for(const item of sorted){
  let best:{bank:number;slot:Rect;short:number;long:number}|undefined;
  for(let bank=0;bank<banks.length;bank++)for(const free of banks[bank]!){
   if(item.width>free.width||item.height>free.height)continue;
   const a=free.width-item.width,b=free.height-item.height,short=Math.min(a,b),long=Math.max(a,b);
   if(!best||short<best.short||(short===best.short&&long<best.long))best={bank,slot:free,short,long};
  }
  if(!best){banks.push([{x:0,y:0,width:size,height:size}]);best={bank:banks.length-1,slot:banks.at(-1)![0]!,short:0,long:0};}
  const used:Rect={x:best.slot.x,y:best.slot.y,width:item.width,height:item.height};
  const freeNext:Rect[]=[];
  for(const free of banks[best.bank]!){
   if(!overlaps(free,used)){freeNext.push(free);continue;}
   if(used.x>free.x)freeNext.push({x:free.x,y:free.y,width:used.x-free.x,height:free.height});
   if(used.x+used.width<free.x+free.width)freeNext.push({x:used.x+used.width,y:free.y,width:free.x+free.width-used.x-used.width,height:free.height});
   if(used.y>free.y)freeNext.push({x:free.x,y:free.y,width:free.width,height:used.y-free.y});
   if(used.y+used.height<free.y+free.height)freeNext.push({x:free.x,y:used.y+used.height,width:free.width,height:free.y+free.height-used.y-used.height});
  }
  // Remove redundant free rectangles, retaining one representative of equals.
  banks[best.bank]=freeNext.filter((a,i)=>!freeNext.some((b,j)=>i!==j&&contains(b,a)&&
   (b.width*b.height>a.width*a.height||j<i)));
  placed.push({...item,bank:best.bank,x:used.x,y:used.y});
 }
 const byId=new Map(placed.map(r=>[r.id,r]));return {bankCount:banks.length,rectangles:requests.map(r=>byId.get(r.id)!)};
}
