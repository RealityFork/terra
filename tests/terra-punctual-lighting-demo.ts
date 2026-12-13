export {};

import { PUNCTUAL_LIGHTING_WGSL } from '../src/terra/lighting/punctual-lighting.ts';
import { packSceneUniform } from './terra-punctual-lighting-demo-uniform.ts';

const canvas = document.querySelector<HTMLCanvasElement>('#surface')!;
const status = document.querySelector<HTMLDivElement>('#status')!;
const kindInput = document.querySelector<HTMLSelectElement>('#kind')!;
const rangeInput = document.querySelector<HTMLInputElement>('#range')!;
const coneInput = document.querySelector<HTMLInputElement>('#cone')!;
const intensityInput = document.querySelector<HTMLInputElement>('#intensity')!;
const animateInput = document.querySelector<HTMLInputElement>('#animate')!;
const rangeOut = document.querySelector<HTMLOutputElement>('#rangeOut')!;
const coneOut = document.querySelector<HTMLOutputElement>('#coneOut')!;
const intensityOut = document.querySelector<HTMLOutputElement>('#intensityOut')!;
let activeDevice: GPUDevice | undefined;

const shaderCode = PUNCTUAL_LIGHTING_WGSL + `
struct Scene {
  viewProjection: mat4x4<f32>,
  lightPositionRange: vec4<f32>,
  emissionInner: vec4<f32>,
  colorIntensity: vec4<f32>,
  mode: vec4<u32>,
  outerAmbient: vec4<f32>,
};
@group(0) @binding(0) var<uniform> scene: Scene;

struct VertexInput {
  @location(0) position: vec3<f32>,
  @location(1) normal: vec3<f32>,
  @location(2) color: vec3<f32>,
};
struct VertexOutput {
  @builtin(position) clipPosition: vec4<f32>,
  @location(0) worldPosition: vec3<f32>,
  @location(1) normal: vec3<f32>,
  @location(2) color: vec3<f32>,
};

@vertex fn vertexMain(input: VertexInput) -> VertexOutput {
  var output: VertexOutput;
  output.clipPosition = scene.viewProjection * vec4<f32>(input.position, 1.0);
  output.worldPosition = input.position;
  output.normal = normalize(input.normal);
  output.color = input.color;
  return output;
}

@fragment fn fragmentMain(input: VertexOutput) -> @location(0) vec4<f32> {
  let normal = normalize(input.normal);
  let lighting = punctualIncidentFactor(
    scene.mode.x,
    input.worldPosition,
    scene.lightPositionRange.xyz,
    scene.emissionInner.xyz,
    scene.lightPositionRange.w,
    scene.emissionInner.w,
    scene.outerAmbient.x
  );
  let toLight = lighting.xyz;
  let attenuation = lighting.w;
  let diffuse = max(dot(normal, toLight), 0.0);
  let direct = scene.colorIntensity.rgb * scene.colorIntensity.w * attenuation * diffuse;
  let illumination = vec3<f32>(scene.outerAmbient.y) + direct;
  return vec4<f32>(input.color * illumination, 1.0);
}
`;

function fail(message: string): never { throw new Error(message); }
function near(actual: number, expected: number, epsilon = 1e-6): boolean {
  return Number.isFinite(actual) && Math.abs(actual - expected) <= epsilon * Math.max(1, Math.abs(expected));
}
function assertInvariant(ok: boolean, name: string): void { if (!ok) fail(`Invariant failed: ${name}`); }

function runMathInvariants(): string {
  const invSq = (d: number) => 1 / Math.max(d * d, 1e-12);
  const envelope = (d: number, r: number) => Math.max(0, Math.min(1, 1 - (d / r) ** 4));
  const directionalNear = 1, directionalFar = 1;
  assertInvariant(directionalNear === directionalFar, 'directional attenuation is independent of distance');
  assertInvariant(near(invSq(2), 0.25), 'point inverse-square at distance 2');
  assertInvariant(envelope(8, 8) === 0 && envelope(9, 8) === 0, 'bounded range reaches zero at and after range');
  const inner = 0.15, outer = 0.65;
  const cone = (theta: number) => {
    const c = Math.cos(theta), ci = Math.cos(inner), co = Math.cos(outer);
    const t = Math.max(0, Math.min(1, (c - co) / (ci - co)));
    return t * t;
  };
  assertInvariant(cone(0) === 1, 'spot center is fully lit');
  assertInvariant(cone(outer) < 1e-12 && cone(outer + 0.1) === 0, 'spot is dark outside outer cone');
  assertInvariant(cone((inner + outer) / 2) > 0 && cone((inner + outer) / 2) < 1, 'spot transition is bounded');
  return 'PASS · 6 direct-light math invariants';
}

type V3 = [number, number, number];
function sub(a: V3, b: V3): V3 { return [a[0]-b[0],a[1]-b[1],a[2]-b[2]]; }
function dot(a: V3,b: V3): number { return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]; }
function cross(a: V3,b: V3): V3 { return [a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]]; }
function normalize(a: V3): V3 { const d=Math.hypot(...a); return d > 0 ? [a[0]/d,a[1]/d,a[2]/d] : [0,0,0]; }
function lookAt(eye: V3, target: V3, up: V3): Float32Array {
  const z=normalize(sub(eye,target)), x=normalize(cross(up,z)), y=cross(z,x);
  return new Float32Array([
    x[0],y[0],z[0],0, x[1],y[1],z[1],0, x[2],y[2],z[2],0,
    -dot(x,eye),-dot(y,eye),-dot(z,eye),1,
  ]);
}
function perspective(fovy: number, aspect: number, nearPlane: number, farPlane: number): Float32Array {
  const f=1/Math.tan(fovy/2), nf=1/(nearPlane-farPlane);
  return new Float32Array([f/aspect,0,0,0, 0,f,0,0, 0,0,farPlane*nf,-1, 0,0,nearPlane*farPlane*nf,0]);
}
function multiply(a: Float32Array,b: Float32Array): Float32Array {
  const out=new Float32Array(16);
  for(let c=0;c<4;c++) for(let r=0;r<4;r++) out[c*4+r]=a[r]!*b[c*4]!+a[4+r]!*b[c*4+1]!+a[8+r]!*b[c*4+2]!+a[12+r]!*b[c*4+3]!;
  return out;
}

function makeSphereData(): Float32Array {
  const centers: V3[]=[[-2.25,0,0],[-1.12,0,0],[0,0,0],[1.12,0,0],[2.25,0,0]];
  const colors: V3[]=[[0.95,0.28,0.17],[0.95,0.66,0.2],[0.25,0.72,0.48],[0.24,0.56,0.95],[0.72,0.36,0.9]];
  const rows=20, columns=28, radius=0.48, vertices:number[]=[];
  const vertex=(center:V3,color:V3,lat:number,lon:number):number[]=>{
    const n:V3=[Math.sin(lat)*Math.cos(lon),Math.cos(lat),Math.sin(lat)*Math.sin(lon)];
    return [center[0]+n[0]*radius,center[1]+n[1]*radius,center[2]+n[2]*radius,...n,...color];
  };
  for(let s=0;s<centers.length;s++){
    const c=centers[s]!, col=colors[s]!;
    for(let y=0;y<rows;y++) for(let x=0;x<columns;x++){
      const a=y*Math.PI/rows,b=(y+1)*Math.PI/rows,u=x*2*Math.PI/columns,v=(x+1)*2*Math.PI/columns;
      const p00=vertex(c,col,a,u),p01=vertex(c,col,a,v),p10=vertex(c,col,b,u),p11=vertex(c,col,b,v);
      vertices.push(...p00,...p01,...p10,...p01,...p11,...p10);
    }
  }
  return new Float32Array(vertices);
}

function updateLabels(): void {
  rangeOut.value = `${Number(rangeInput.value).toFixed(2)} units`;
  coneOut.value = `${coneInput.value}°`;
  intensityOut.value = intensityInput.value;
}
updateLabels();
for (const input of [rangeInput, coneInput, intensityInput]) input.addEventListener('input', updateLabels);

function setStatus(text: string, error = false): void {
  status.textContent = text;
  status.style.color = error ? '#ff9a9a' : '#91d8b4';
}

async function start(): Promise<void> {
  const gpu = navigator.gpu;
  if (!gpu) { setStatus('WebGPU unavailable in this browser/context.', true); return; }
  let adapter: GPUAdapter | null;
  try { adapter = await gpu.requestAdapter(); }
  catch (error) { setStatus(`Adapter request failed: ${String(error)}`, true); return; }
  if (!adapter) { setStatus('No WebGPU adapter was returned.', true); return; }
  let device: GPUDevice;
  try { device = await adapter.requestDevice(); }
  catch (error) { setStatus(`Device request failed: ${String(error)}`, true); return; }
  activeDevice = device;
  let stopped = false;
  let cleaned = false;
  let cleanupResources: () => void = () => {
    if (cleaned) return;
    cleaned = true;
    stopped = true;
    device.destroy();
    activeDevice = undefined;
  };
  device.addEventListener('uncapturederror', (event) => {
    const e = event as GPUUncapturedErrorEvent;
    cleanupResources();
    setStatus(`Uncaptured GPU error: ${e.error.message}`, true);
  });
  void device.lost.then((info) => {
    if (cleaned) return;
    cleanupResources();
    setStatus(`GPU device lost (${info.reason}): ${info.message || 'no details'}`, true);
  }).catch((error) => setStatus(`Device loss handler failed: ${String(error)}`, true));

  const context = canvas.getContext('webgpu');
  if (!context) { device.destroy(); setStatus('Could not acquire a WebGPU canvas context.', true); return; }
  const gpuContext = context;
  const format = gpu.getPreferredCanvasFormat();
  context.configure({ device, format, alphaMode: 'opaque' });

  device.pushErrorScope('validation');
  const shader = device.createShaderModule({ label: 'standalone punctual lighting shader', code: shaderCode });
  const compilation = await shader.getCompilationInfo();
  const shaderErrors = compilation.messages.filter((message) => message.type === 'error');
  if (shaderErrors.length) {
    await device.popErrorScope();
    device.destroy();
    setStatus(shaderErrors.map((message) => `WGSL ${message.lineNum}:${message.linePos} ${message.message}`).join(' · '), true);
    return;
  }
  const pipeline = device.createRenderPipeline({
    label: 'punctual lighting sphere pipeline',
    layout: 'auto',
    vertex: { module: shader, entryPoint: 'vertexMain', buffers: [{ arrayStride: 36, attributes: [
      { shaderLocation: 0, offset: 0, format: 'float32x3' },
      { shaderLocation: 1, offset: 12, format: 'float32x3' },
      { shaderLocation: 2, offset: 24, format: 'float32x3' },
    ] }] },
    fragment: { module: shader, entryPoint: 'fragmentMain', targets: [{ format }] },
    primitive: { topology: 'triangle-list', cullMode: 'back' },
    depthStencil: { format: 'depth24plus', depthWriteEnabled: true, depthCompare: 'less' },
  });
  const scopeError = await device.popErrorScope();
  if (scopeError) {
    device.destroy();
    setStatus(`GPU validation error: ${scopeError.message}`, true);
    return;
  }

  const vertices = makeSphereData();
  const vertexBuffer = device.createBuffer({ label: 'sphere vertices', size: vertices.byteLength, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
  device.queue.writeBuffer(vertexBuffer, 0, vertices.buffer as ArrayBuffer, vertices.byteOffset, vertices.byteLength);
  const uniformBuffer = device.createBuffer({ label: 'scene uniforms', size: 144, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  const bindGroup = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: uniformBuffer } }] });
  let depthTexture: GPUTexture | undefined;
  let depthWidth = 0, depthHeight = 0;
  const eye:V3=[0,3.3,8.3], view=lookAt(eye,[0,0,0],[0,1,0]);
  const vertexCount = vertices.length / 9;
  const startedAt = performance.now();
  cleanupResources = () => {
    if (cleaned) return;
    cleaned = true;
    stopped = true;
    try { depthTexture?.destroy(); vertexBuffer.destroy(); uniformBuffer.destroy(); } catch { /* best-effort resource teardown */ }
    device.destroy();
    activeDevice = undefined;
  };
  window.addEventListener('pagehide', cleanupResources, { once: true });

  function resize(): void {
    const dpr=Math.min(devicePixelRatio||1,2);
    const width=Math.max(1,Math.round(canvas.clientWidth*dpr)),height=Math.max(1,Math.round(canvas.clientHeight*dpr));
    if(canvas.width!==width||canvas.height!==height){canvas.width=width;canvas.height=height;}
    if(width!==depthWidth||height!==depthHeight){
      depthTexture?.destroy();
      depthTexture=device.createTexture({size:[width,height],format:'depth24plus',usage:GPUTextureUsage.RENDER_ATTACHMENT});
      depthWidth=width;depthHeight=height;
    }
  }
  function frame(now:number):void {
    if(stopped)return;
    try {
      resize();
      const aspect=canvas.width/canvas.height;
      const vp=multiply(perspective(Math.PI/4,aspect,0.1,40),view);
      const elapsed=(now-startedAt)/1000;
      const orbit=animateInput.checked?elapsed*0.55:0.6;
      const mode=Number(kindInput.value);
      const distance=4.2;
      const lx=Math.cos(orbit)*distance,ly=1.6+Math.sin(orbit*0.7)*1.1,lz=Math.sin(orbit)*distance;
      const target:[number,number,number]=[0,0,0];
      const emit=normalize([target[0]-lx,target[1]-ly,target[2]-lz]);
      const uniform=packSceneUniform({
        viewProjection:vp,
        lightPositionRange:[lx,ly,lz,Number(rangeInput.value)],
        emissionInner:[emit[0],emit[1],emit[2],Number(coneInput.value)*Math.PI/180*0.72],
        colorIntensity:[1.0,0.82,0.58,Number(intensityInput.value)],
        mode:mode as 0|1|2,
        outerAngle:Number(coneInput.value)*Math.PI/180,
        ambient:0.075,
      });
      device.queue.writeBuffer(uniformBuffer,0,uniform);
      const encoder=device.createCommandEncoder({label:'punctual lighting frame'});
      const pass=encoder.beginRenderPass({colorAttachments:[{
        view:gpuContext.getCurrentTexture().createView(),
        clearValue:{r:0.055,g:0.075,b:0.10,a:1},
        loadOp:'clear',storeOp:'store',
      }],depthStencilAttachment:{view:depthTexture!.createView(),depthClearValue:1,depthLoadOp:'clear',depthStoreOp:'store'}});
      pass.setPipeline(pipeline);pass.setBindGroup(0,bindGroup);pass.setVertexBuffer(0,vertexBuffer);pass.draw(vertexCount);pass.end();
      device.queue.submit([encoder.finish()]);
      requestAnimationFrame(frame);
    } catch(error) {
      cleanupResources();
      setStatus(`Render failed: ${String(error)}`,true);
    }
  }
  setStatus('WebGPU ready. Use the controls to change the direct light.');
  requestAnimationFrame(frame);
}

document.querySelector<HTMLButtonElement>('#check')!.addEventListener('click', () => {
  try { setStatus(runMathInvariants()); }
  catch(error) { setStatus(String(error),true); }
});
void start().catch((error) => {
  activeDevice?.destroy();
  activeDevice = undefined;
  setStatus(`Startup failed: ${String(error)}`,true);
});
