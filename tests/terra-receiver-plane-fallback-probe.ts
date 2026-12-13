import { createDirectionalShadowMap, directionalShadowPcfWgsl } from '../src/terra/lighting/shadows/directional-shadow.ts';
import { terraViewerShadowShader } from '../src/terra/viewer/materials/viewer-shader.ts';
import { withTerraStaticReceiverPlaneShadow } from '../src/terra/renderer/static/static-renderer-receiver-plane-shadow.ts';

/** GPU comparison of actual fallback function vs legacy PCF with explicitly near-singular derivatives. */
export async function receiverPlaneFallbackProbe(device: GPUDevice) {
  const shadow=await createDirectionalShadowMap(device,{width:32,height:32});
  const data=new Float32Array([-1,-1,.399, 0,-1,.399, -1,1,.399, 0,-1,.399, 0,1,.399, -1,1,.399]);
  const vertices=device.createBuffer({size:data.byteLength,usage:GPUBufferUsage.VERTEX|GPUBufferUsage.COPY_DST});
  const output=device.createTexture({size:[2,1],format:'rgba8unorm',usage:GPUTextureUsage.RENDER_ATTACHMENT|GPUTextureUsage.COPY_SRC});
  const read=device.createBuffer({size:256,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});
  try {
    device.queue.writeBuffer(vertices,0,data);
    const original=withTerraStaticReceiverPlaneShadow(terraViewerShadowShader);
    const marker='fn terraReceiverPlaneShadow(';
    if(original.split(marker).length!==2)throw new Error('receiver-plane helper seam changed');
    const helper=marker+original.split(marker)[1]!;
    const module=device.createShaderModule({code:`
      ${directionalShadowPcfWgsl}
      ${helper}
      @vertex fn vs(@builtin(vertex_index) index:u32)->@builtin(position) vec4<f32> {
        var points=array<vec2<f32>,3>(vec2<f32>(-1,-1),vec2<f32>(3,-1),vec2<f32>(-1,3));
        return vec4<f32>(points[index],0,1);
      }
      @fragment fn fs(@builtin(position) pixel:vec4<f32>)->@location(0) vec4<f32> {
        let clip=vec4<f32>(0.03125,-0.03125,0.4,1);
        var visibility=terraDirectionalShadow(clip,0.0);
        if(pixel.x>1.0) {visibility=terraReceiverPlaneShadow(clip,0.0,vec3<f32>(1,0,0),vec3<f32>(1,1e-8,0.0001));}
        return vec4<f32>(visibility,0,0,1);
      }`});
    const info=await module.getCompilationInfo();
    const errors=info.messages.filter(item=>item.type==='error');if(errors.length)throw new Error('fallback shader: '+errors.map(e=>e.message).join('; '));
    const pipeline=device.createRenderPipeline({layout:'auto',vertex:{module,entryPoint:'vs'},
      fragment:{module,entryPoint:'fs',targets:[{format:'rgba8unorm'}]},primitive:{topology:'triangle-list'}});
    const group=device.createBindGroup({layout:pipeline.getBindGroupLayout(0),entries:[{binding:0,resource:shadow.depthView},{binding:1,resource:shadow.comparisonSampler}]});
    const encoder=device.createCommandEncoder();
    shadow.encodeCasters(encoder,vertices,6,new Float32Array([1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1]));
    const pass=encoder.beginRenderPass({colorAttachments:[{view:output.createView(),loadOp:'clear',storeOp:'store',clearValue:{r:0,g:0,b:0,a:1}}]});
    pass.setPipeline(pipeline);pass.setBindGroup(0,group);pass.draw(3);pass.end();
    encoder.copyTextureToBuffer({texture:output},{buffer:read,bytesPerRow:256},[2,1]);device.queue.submit([encoder.finish()]);
    await read.mapAsync(GPUMapMode.READ);const bytes=new Uint8Array(read.getMappedRange()).slice(0,8);read.unmap();
    const baseline=bytes[0]!,fallback=bytes[4]!;
    if(baseline<20||baseline>235||fallback!==baseline)throw new Error('Near-singular GPU fallback mismatch: '+JSON.stringify({baseline,fallback}));
    return {baseline,fallback,scope:'explicit near-singular derivative inputs to production receiver-plane function'};
  } finally {
    await device.queue.onSubmittedWorkDone().catch(()=>{});
    read.destroy();output.destroy();vertices.destroy();shadow.destroy();
  }
}
