/** Sampled terrain elevations in metres along a horizontal survey line. Gaps remain blank. */
export function elevationProfile(title: string) {
  const figure=document.createElement('figure');
  figure.className='elevation-profile';
  const caption=document.createElement('figcaption');
  caption.textContent=title;
  const graph=document.createElement('canvas');
  graph.setAttribute('role','img');
  figure.append(caption,graph);
  let heights:readonly (number|undefined)[]=[];
  let distance=0, ceiling:number|undefined, fog=0;
  function draw(){
    const width=Math.round(graph.clientWidth), height=140;
    if(!width || figure.hidden)return;
    const ratio=Math.min(2,window.devicePixelRatio);
    graph.width=Math.round(width*ratio); graph.height=Math.round(height*ratio);
    const ctx=graph.getContext('2d')!;
    ctx.scale(ratio,ratio);
    const valid=heights.filter((h):h is number=>h!==undefined);
    if(!valid.length)return;
    const min=Math.min(...valid), max=Math.max(...valid);
    const bottom=height-24, top=12, left=9, right=width-8;
    const low=Math.floor(Math.min(min,ceiling??min)/250)*250;
    const high=Math.max(low+250,Math.ceil(Math.max(max,ceiling??max)/250)*250);
    const y=(h:number)=>bottom-(h-low)/(high-low)*(bottom-top);
    const x=(index:number)=>left+(right-left)*index/Math.max(1,heights.length-1);
    if(ceiling!==undefined && fog>0){
      const gradient=ctx.createLinearGradient(0,y(ceiling),0,bottom);
      gradient.addColorStop(0,'rgba(145,197,205,.1)');
      gradient.addColorStop(1,'rgba(145,197,205,'+(.25+.55*fog)+')');
      ctx.fillStyle=gradient;ctx.fillRect(left,y(ceiling),right-left,bottom-y(ceiling));
      ctx.strokeStyle='#b5e1e6';ctx.setLineDash([4,3]);
      ctx.beginPath();ctx.moveTo(left,y(ceiling));ctx.lineTo(right,y(ceiling));ctx.stroke();ctx.setLineDash([]);
    }
    // Fill each continuous run separately so a ray that missed cannot bridge a gap.
    let i=0;
    while(i<heights.length){
      if(heights[i]===undefined){i++;continue;}
      ctx.beginPath();ctx.moveTo(x(i),bottom);
      while(i<heights.length && heights[i]!==undefined){
        ctx.lineTo(x(i),y(heights[i]!));i++;
      }
      ctx.lineTo(x(i-1),bottom);ctx.closePath();ctx.fillStyle='#877b60';ctx.fill();
    }
    ctx.fillStyle='#f7edda';ctx.font='11px system-ui';ctx.textAlign='left';
    ctx.fillText(Math.round(max)+' m max',left,top+9);
    ctx.fillText('0',left,height-6);ctx.textAlign='right';
    ctx.fillText((distance/1000).toFixed(2)+' km',right,height-6);
    graph.setAttribute('aria-label',title+', '+Math.round(distance)+' m horizontally. Elevation '+Math.round(min)+' to '+Math.round(max)+' m.'+
      (ceiling!==undefined?' Fog ceiling '+Math.round(ceiling)+' m.':''));
  }
  const observer=new ResizeObserver(draw);
  observer.observe(graph);
  return {figure,update(values:readonly (number|undefined)[],length:number,limit?:number,density=0){
    heights=values;distance=length;ceiling=limit;fog=density;draw();
  },dispose(){observer.disconnect();figure.remove();}};
}
