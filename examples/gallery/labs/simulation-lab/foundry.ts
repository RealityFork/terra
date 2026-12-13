import type { TerraTerrainDraw } from '@realityfork/terra/render';
import { mat4 } from '../engine-lab.ts';
import { createTerraSphere, createTerraStaticGlbRenderer } from '@realityfork/terra/render';
import { floatToHalf } from '../engine-lab.ts';
import { integrateSpecularBrdfLut } from '../engine-lab.ts';
import { frame, orbit, ray, size, type V3 } from '../common.ts';
import type { View } from '../ui.ts';
import { createFoundryParticles, maxFoundrySpheres } from './foundry-particles.ts';
import { createFoundryNanite, foundryNaniteVertex, type FoundryLodSettings } from './foundry-nanite.ts';
import { createFoundryMeteor } from './foundry-meteor.ts';
import hash from './foundry-hash.wgsl?raw';
import source from './foundry.wgsl?raw';

const center: V3 = [0, 0, 0];
const fov = 50 * Math.PI / 180;
const paper: V3 = [2, 2, 2];
const depthFormat: GPUTextureFormat = 'depth24plus';
const colorFormat: GPUTextureFormat = 'rgba16float';

type Surface = {
  readonly width: number;
  readonly height: number;
  readonly textures: readonly GPUTexture[];
  readonly distances: GPUTextureView;
  readonly materials: GPUTextureView;
  readonly ids: GPUTextureView;
  readonly depth: GPUTextureView;
  readonly aoView: GPUTextureView;
  readonly ao: GPUBindGroup;
  readonly resolve: GPUBindGroup;
};

export async function createFoundryDraw(device: GPUDevice, bodies: GPUBuffer, meteorites = false, basalt = false,
  lod?: FoundryLodSettings) {
  const shader = device.createShaderModule({ label: 'Foundry opal and contact lighting', code: hash + source });
  const meshShader = lod ? device.createShaderModule({label:'Foundry Nanite Lite mesh',code:hash+source+foundryNaniteVertex}) : shader;
  const depthStencil = { format: depthFormat, depthWriteEnabled: true, depthCompare: 'less' as const };
  const targets: GPUColorTargetState[] = [{ format: 'r32float' }, { format: colorFormat }, { format: 'r16uint' }];
  const [capture, captureMesh, occlusion, resolve] = await Promise.all([
    device.createRenderPipelineAsync({
      label: 'Foundry sphere depth and normals', layout: 'auto',
      vertex: { module: shader, entryPoint: 'sphereVertex' },
      fragment: { module: shader, entryPoint: 'sphereSurface', targets },
      depthStencil,
    }),
    device.createRenderPipelineAsync({
      label: meteorites ? 'Foundry faceted meteorite' : 'Foundry indexed 32 × 16 sphere mesh', layout: 'auto',
      vertex: { module: meshShader, entryPoint: lod ? 'naniteMesh' : 'sphereMesh', buffers: [
        {arrayStride:12,attributes:[{shaderLocation:0,offset:0,format:'float32x3'}]},
      ] },
      fragment: { module: shader, entryPoint: meteorites ? 'meteorSurface' : 'meshSurface', targets },
      primitive: { cullMode: 'back' },
      depthStencil,
    }),
    device.createRenderPipelineAsync({
      label: 'Foundry screen-space horizons', layout: 'auto',
      vertex: { module: shader, entryPoint: 'fullscreen' },
      fragment: { module: shader, entryPoint: 'horizonOcclusion', targets: [{ format: 'r8unorm' }] },
    }),
    device.createRenderPipelineAsync({
      label: 'Foundry subsurface material and filtered occlusion', layout: 'auto',
      vertex: { module: shader, entryPoint: 'fullscreen' },
      fragment: { module: shader, entryPoint: 'material', constants: { basaltSurface: basalt ? 1 : 0 }, targets: [{ format: colorFormat }] },
      depthStencil: { format: depthFormat, depthWriteEnabled: false, depthCompare: 'always' },
    }),
  ]);
  const data = new Float32Array(40);
  const uniform = device.createBuffer({
    label: 'Foundry camera and core', size: data.byteLength,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });
  const frameBinding = { binding: 0, resource: { buffer: uniform } };
  const group = (pipeline: GPURenderPipeline) => device.createBindGroup({
    layout: pipeline.getBindGroupLayout(0), entries: [frameBinding, { binding: 1, resource: { buffer: bodies } }],
  });
  const analyticGroup = group(capture);
  const meshGroup = lod ? device.createBindGroup({layout:captureMesh.getBindGroupLayout(0),entries:[frameBinding]}) : group(captureMesh);
  const meteor = meteorites ? createFoundryMeteor() : undefined;
  const mesh = meteor ?? createTerraSphere({ radius: 1, segments: 32, rings: 16 });
  const vertices = new Float32Array(mesh.positions), indices = new Uint16Array(mesh.indices);
  if (!meteor) {
    // Match the reference sphere's longitude orientation and triangle diagonals.
    for (let vertex = 0; vertex < vertices.length; vertex += 3) vertices[vertex] *= -1;
    for (let triangle = 0; triangle < indices.length; triangle += 3) {
      const second = indices[triangle+1];
      indices[triangle+1] = indices[triangle+2];
      indices[triangle+2] = second;
    }
  }
  const nanite = lod ? await createFoundryNanite(device,bodies,captureMesh,vertices,indices,lod) : undefined;
  const meshVertex = device.createBuffer({label:'Foundry sphere vertices',size:vertices.byteLength,usage:GPUBufferUsage.VERTEX|GPUBufferUsage.COPY_DST});
  const meshIndex = device.createBuffer({label:'Foundry sphere indices',size:indices.byteLength,usage:GPUBufferUsage.INDEX|GPUBufferUsage.COPY_DST});
  device.queue.writeBuffer(meshVertex,0,vertices);
  device.queue.writeBuffer(meshIndex,0,indices);
  const brdf = integrateSpecularBrdfLut({ width: 16, height: 16, sampleCount: 4096 });
  const brdfTexture = device.createTexture({
    label: 'Foundry GGX directional albedo',
    size: [brdf.width, brdf.height], format: 'rg16float',
    usage: GPUTextureUsage.COPY_DST | GPUTextureUsage.TEXTURE_BINDING,
  });
  device.queue.writeTexture({ texture: brdfTexture }, Uint16Array.from(brdf.ab, floatToHalf),
    { bytesPerRow: brdf.width*4 }, [brdf.width,brdf.height]);
  const brdfView = brdfTexture.createView();
  const sampleLinear = device.createSampler({ minFilter: 'linear', magFilter: 'linear' });
  let surface: Surface | undefined;
  const pending = new Set<Promise<void>>();

  function retire(target: Surface) {
    const done = device.queue.onSubmittedWorkDone().catch(() => {}).then(() => {
      for (const texture of target.textures) texture.destroy();
    });
    pending.add(done);
    void done.then(() => pending.delete(done));
  }

  function allocate(width: number, height: number) {
    if (surface?.width === width && surface.height === height) return surface;
    const textures = [
      device.createTexture({ label: 'Foundry view depth', size: [width,height], format: 'r32float',
        usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING }),
      device.createTexture({ label: 'Foundry normals and roughness', size: [width,height], format: colorFormat,
        usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING }),
      device.createTexture({ label: 'Foundry particle IDs', size: [width,height], format: 'r16uint',
        usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING }),
      device.createTexture({ label: 'Foundry geometry depth', size: [width,height], format: depthFormat,
        usage: GPUTextureUsage.RENDER_ATTACHMENT }),
      device.createTexture({ label: 'Foundry ambient occlusion', size: [width,height], format: 'r8unorm',
        usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING }),
    ] as const;
    const [distances,materials,ids,depth,aoView] = textures.map(texture=>texture.createView()) as [
      GPUTextureView,GPUTextureView,GPUTextureView,GPUTextureView,GPUTextureView,
    ];
    const geometryBindings = [frameBinding,{binding:2,resource:distances},{binding:3,resource:materials}];
    const ao = device.createBindGroup({layout:occlusion.getBindGroupLayout(0),entries:geometryBindings});
    const group = device.createBindGroup({layout:resolve.getBindGroupLayout(0),entries:[
      ...geometryBindings, {binding:4,resource:aoView}, {binding:5,resource:ids},
      {binding:6,resource:brdfView}, {binding:7,resource:sampleLinear},
    ]});
    if (surface) retire(surface);
    return surface = { width,height,textures,distances,materials,ids,depth,aoView,ao,resolve:group };
  }

  const draw: TerraTerrainDraw = {
    get gpuBytes() {
      return uniform.size + meshVertex.size + meshIndex.size + brdf.width*brdf.height*4 +
        (surface ? surface.width*surface.height*19 : 0);
    },
    setMesh() {},
    encode(pass) {
      if (!surface) return 0;
      pass.setPipeline(resolve); pass.setBindGroup(0,surface.resolve); pass.draw(3);
      return 1;
    },
    async dispose() {
      if (surface) retire(surface);
      surface = undefined;
      await Promise.all(pending);
      nanite?.dispose(); uniform.destroy(); meshVertex.destroy(); meshIndex.destroy(); brdfTexture.destroy();
    },
  };
  return {
    draw, triangles: indices.length / 3, lodCounters: nanite?.counters,
    update(pose: ReturnType<ReturnType<typeof orbit>>, canvas: HTMLCanvasElement, core: V3, radius: number, scale: number,
      count: number, analytic: boolean) {
      const { width,height } = canvas;
      const output = allocate(width,height);
      data.set(pose.view,0); data.set(pose.projection,16);
      data.set([...core,radius],32); data.set([width,height,scale,0],36);
      device.queue.writeBuffer(uniform,0,data);
      const encode = device.createCommandEncoder({ label:'Foundry sphere capture' });
      if (!analytic) nanite?.encode(encode,count,scale,pose.clip,width,height);
      const pass = encode.beginRenderPass({
        colorAttachments: [output.distances,output.materials,output.ids].map(view => ({ view, clearValue:[0,0,0,0],
          loadOp:'clear' as const, storeOp:'store' as const })),
        depthStencilAttachment: { view:output.depth, depthClearValue:1,depthLoadOp:'clear',depthStoreOp:'discard' },
      });
      if (analytic) {
        pass.setPipeline(capture); pass.setBindGroup(0,analyticGroup);
        pass.draw(6,count);
      } else {
        pass.setPipeline(captureMesh); pass.setBindGroup(0,meshGroup);
        if (nanite) nanite.draw(pass);
        else {
          pass.setVertexBuffer(0,meshVertex); pass.setIndexBuffer(meshIndex,'uint16');
          pass.drawIndexed(indices.length,count);
        }
      }
      pass.end();
      const ao = encode.beginRenderPass({colorAttachments:[
        {view:output.aoView,clearValue:[1,0,0,0],loadOp:'clear',storeOp:'store'},
      ]});
      ao.setPipeline(occlusion); ao.setBindGroup(0,output.ao); ao.draw(3); ao.end();
      device.queue.submit([encode.finish()]);
      if (!analytic) nanite?.submitted();
    },
  };
}

function pointerTarget(canvas: HTMLCanvasElement, pose: ReturnType<ReturnType<typeof orbit>>, x: number, y: number): V3 {
  const { origin,direction } = ray(canvas,pose,x,y);
  const back: V3 = [pose.view[2]!,pose.view[6]!,pose.view[10]!];
  const depth = -origin[0]*back[0]-origin[1]*back[1]-origin[2]*back[2];
  const distance = depth/(direction[0]*back[0]+direction[1]*back[1]+direction[2]*back[2]);
  return [origin[0]+direction[0]*distance,origin[1]+direction[1]*distance,origin[2]+direction[2]*distance];
}

export async function mountFoundry(view: View) {
  const { canvas } = view;
  const url = new URL(location.href);
  const fullscreen = url.searchParams.get('benchmark') === '1';
  const rawCount = Number(url.searchParams.get('count'));
  const initialCount = Number.isSafeInteger(rawCount) && rawCount > 0 ? Math.min(rawCount,maxFoundrySpheres) : 2000;
  document.body.classList.toggle('foundry-benchmark',fullscreen);
  const controller = new AbortController();
  const render = await createTerraStaticGlbRenderer(canvas, {
    outputColor: 'hdr-reinhard', canvasSizing: 'backing-store', directLighting: 'bounded',
  });
  let simulation: Awaited<ReturnType<typeof createFoundryParticles>> | undefined;
  let presentation: Awaited<ReturnType<typeof createFoundryDraw>> | undefined;
  let live = true;
  async function dispose() {
    live = false;
    controller.abort();
    await Promise.all([presentation?.draw.dispose(),simulation?.dispose()]);
    await render.dispose();
  }

  try {
    const sim = simulation = await createFoundryParticles(render.device);
    const meteorites = url.searchParams.get('render') === 'meteorites';
    const basalt = meteorites && url.searchParams.get('surface') !== 'opal';
    const wasAnalytic = url.searchParams.get('render') === 'analytic';
    const requested = Number(url.searchParams.get('lod') ?? '2');
    const tolerance = [0,1,2,4,8].includes(requested) ? requested : 0;
    const lod = tolerance && !wasAnalytic ? {capacity:initialCount,pixelTolerance:tolerance} : undefined;
    const pearl = presentation = await createFoundryDraw(render.device,sim.bodies,meteorites,basalt,lod);
    const counts = [...new Set([1000,2000,4000,5000,10_000,20_000,30_000,50_000,maxFoundrySpheres,initialCount])].sort((a,b)=>a-b);
    const population = view.choice('Bodies',counts.map(value=>value.toLocaleString('en-US')));
    population.selectedIndex=counts.indexOf(initialCount);
    const geometry = view.choice('Geometry',['Matched sphere mesh','Analytic spheres','Faceted meteorites']);
    geometry.selectedIndex=meteorites ? 2 : Number(wasAnalytic);
    if (!wasAnalytic) {
      const tolerances=[0,1,2,4,8];
      const detail=view.choice('Nanite Lite',['Full mesh',...tolerances.slice(1).map(t=>t+' px')]);
      detail.selectedIndex=tolerances.indexOf(tolerance);
      detail.addEventListener('change',()=>{
        url.searchParams.set('lod',String(tolerances[detail.selectedIndex]));
        location.assign(url.href);
      },{signal:controller.signal});
      if(pearl.lodCounters){
        const countsOutput=view.output();
        countsOutput.hidden=true;
        view.button('Read LOD counters',async ()=>{
          if(!live)return;
          const stats=await pearl.lodCounters!();
          if(live){countsOutput.hidden=false;countsOutput.value=stats.visible.toLocaleString('en-US')+' visible · '+stats.triangles.toLocaleString('en-US')+' triangles';}
        });
      }
    }
    if (meteorites) {
      const surface = view.choice('Surface',['Basalt','Opal (benchmark)']);
      surface.selectedIndex = basalt ? 0 : 1;
      surface.addEventListener('change',()=>{
        url.searchParams.set('surface',surface.selectedIndex === 0 ? 'basalt' : 'opal');
        location.assign(url.href);
      },{signal:controller.signal});
    }
    const coreSize = view.range('Core radius',.5,3,1,.01);
    const scale = view.range(meteorites ? 'Meteorite scale' : 'Sphere scale',.5,3,1,.01);
    const maxSpeed = view.range('Maximum speed',0,.1,.025,.0001);
    const readout = view.output();
    readout.classList.add('foundry-stats');
    const getPose = orbit(canvas,center,7,0,0,[.85,2]);
    const signal=controller.signal;
    const core: [number,number,number] = [0,0,0];
    let pointer: {x:number;y:number} | undefined;
    let paused=false, following=true, reset=true;
    let previousGpuFrame: Promise<void> | undefined;
    let sampleStart = 0, rendered = 0;
    const benchmark = document.createElement('a');
    benchmark.textContent = fullscreen ? 'Exit full canvas' : 'Open full-canvas benchmark';
    const compare = document.createElement('a');
    const comparison = import.meta.env.VITE_TERRA_COMPARISON_URL;
    if (comparison) {
      compare.textContent = 'Compare Terra, Pixi and Three.js ↗';
      readout.after(compare, benchmark);
    } else readout.after(benchmark);
    function updateLinks() {
      url.searchParams.set('count',String(counts[population.selectedIndex]));
      if(geometry.selectedIndex===2) url.searchParams.set('render','meteorites');
      else if(geometry.selectedIndex===1) url.searchParams.set('render','analytic');
      else url.searchParams.delete('render');
      history.replaceState(null,'',url);
      if (compare.isConnected) compare.href = comparison + url.search;
      const viewUrl=new URL(url);
      if(fullscreen) viewUrl.searchParams.delete('benchmark');
      else viewUrl.searchParams.set('benchmark','1');
      benchmark.href=viewUrl.href;
    }
    updateLinks();
    view.button('Follow pointer',button=>{
      following=!following;
      button.setAttribute('aria-pressed',String(following));
    }).setAttribute('aria-pressed','true');
    view.button('Reset',()=>{reset=true;});
    const pause = view.button('Pause',button=>{
      paused=!paused;
      button.textContent=paused?'Resume':'Pause';
      button.setAttribute('aria-pressed',String(paused));
    });
    pause.setAttribute('aria-pressed','false');
    population.addEventListener('change',()=>{
      reset=true;
      updateLinks();
      if (lod && counts[population.selectedIndex]! > lod.capacity) location.reload();
    },{signal});
    geometry.addEventListener('change',()=>{
      updateLinks();
      if ((geometry.selectedIndex === 2) !== meteorites || (geometry.selectedIndex === 1 && lod) || (wasAnalytic && tolerance)) location.reload();
    },{signal});
    canvas.addEventListener('pointermove',event=>{pointer={x:event.clientX,y:event.clientY};},{signal});
    canvas.addEventListener('pointerleave',()=>{pointer=undefined;},{signal});
    canvas.addEventListener('pointercancel',()=>{pointer=undefined;},{signal});
    window.addEventListener('keydown',event=>{
      if(event.key==='Escape'&&fullscreen) location.href=benchmark.href;
      if(event.code==='Space'&&!(event.target instanceof HTMLElement && event.target.matches('button, select, input, a'))) {
        event.preventDefault(); pause.click();
      }
    },{signal});
    view.hint('Move the pointer to guide the core. Drag to orbit, scroll to zoom, and press Space to pause.',{
      text:'Algorithm reference · Kevin Levron, GPU-Side Physics',href:'https://github.com/klevron/test-webgpu/tree/master/src/test2',
    });

    view.run(async ()=>{
      await previousGpuFrame;
      if (!live) return false;
      const resize = size(canvas,render,1);
      if(resize) await resize;
      if (!live) return false;
      const aspect = canvas.width/canvas.height;
      const pose = getPose(aspect,false,fov);
      mat4.perspectiveZO(pose.projection,fov,aspect,.1,2000);
      mat4.multiply(pose.clip,pose.projection,pose.view);
      if (reset) core.fill(0);
      if (!paused) {
        const target = following && pointer ? pointerTarget(canvas,pose,pointer.x,pointer.y) : center;
        for(let axis=0;axis<3;axis++) core[axis]=core[axis]!+(target[axis]!-core[axis]!)*.1;
      }
      const count = counts[population.selectedIndex]!;
      const radius = coreSize.valueAsNumber, radiusScale = scale.valueAsNumber;
      if (reset) {
        readout.value = `${count.toLocaleString('en-US')} ${meteorites ? 'meteorites' : 'spheres'}`;
        sampleStart=0; rendered=0;
      }
      sim.update(count,core,radius,radiusScale,maxSpeed.valueAsNumber,reset,paused);
      reset=false;
      pearl.update(pose,canvas,core,radius,radiusScale,count,geometry.selectedIndex===1);
      render.render(frame(pose,paper),{terrain:pearl.draw});
      previousGpuFrame = render.device.queue.onSubmittedWorkDone().then(()=>{
        if(!live)return;
        const now = performance.now();
        if(!sampleStart) {
          sampleStart=now;
          return;
        }
        rendered++;
        if(now-sampleStart>=500) {
          readout.value=`${count.toLocaleString('en-US')} ${meteorites ? 'meteorites' : 'spheres'} · ${(rendered*1000/(now-sampleStart)).toFixed(1)} FPS · ${((now-sampleStart)/rendered).toFixed(2)} ms/frame`;
          sampleStart=now; rendered=0;
        }
      });
    },()=>{void dispose();});
  } catch(error) {
    await dispose();
    throw error;
  }
}
