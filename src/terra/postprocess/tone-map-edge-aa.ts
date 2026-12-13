/**
 * Opt-in edge-aware postprocess fused with Reinhard output. Five HDR samples
 * are tone-mapped before blending across high-contrast edges in linear display
 * space. It can soften textures, cannot reconstruct subpixel geometry, and
 * does not replace multisampling or temporal AA.
 */
export const TERRA_TONEMAP_EDGE_AA_WGSL=/* wgsl */ `
@group(0) @binding(0) var hdrColor:texture_2d<f32>;
struct Exposure {value:vec4f};
@group(0) @binding(1) var<uniform> exposure:Exposure;
struct Out {@builtin(position) position:vec4f}
@vertex fn fullscreenVertex(@builtin(vertex_index) i:u32)->Out{
 let points=array<vec2f,3>(vec2f(-1,-1),vec2f(3,-1),vec2f(-1,3));
 var output:Out;output.position=vec4f(points[i],0,1);return output;
}
fn sampleMapped(p:vec2i)->vec3f{
 let last=vec2i(textureDimensions(hdrColor))-vec2i(1);
 let hdr=max(textureLoad(hdrColor,clamp(p,vec2i(0),last),0).rgb,vec3f(0))*exposure.value.x;
 return hdr/(hdr+vec3f(1));
}
fn luma(c:vec3f)->f32{return dot(c,vec3f(.2126,.7152,.0722));}
@fragment fn toneMapFragment(input:Out)->@location(0) vec4f{
 let p=vec2i(input.position.xy);
 let c=sampleMapped(p);let left=sampleMapped(p+vec2i(-1,0));let right=sampleMapped(p+vec2i(1,0));
 let up=sampleMapped(p+vec2i(0,-1));let down=sampleMapped(p+vec2i(0,1));
 let lc=luma(c);let ll=luma(left);let lr=luma(right);let lu=luma(up);let ld=luma(down);
 let low=min(lc,min(min(ll,lr),min(lu,ld)));let high=max(lc,max(max(ll,lr),max(lu,ld)));
 let contrast=high-low;var mapped=c;
 if(contrast>0.08&&contrast>high*0.15){
  let gx=abs(lr-ll);let gy=abs(ld-lu);
  let across=select((up+down)*0.5,(left+right)*0.5,gx>=gy);
  let factor=0.30*clamp((contrast-0.08)/max(contrast,1e-6),0.0,1.0);
  mapped=mix(c,across,factor);
 }
 let linearSegment=mapped*12.92;
 let nonlinearSegment=1.055*pow(mapped,vec3f(1.0/2.4))-vec3f(.055);
 return vec4f(select(linearSegment,nonlinearSegment,mapped>vec3f(.0031308)),1);
}
`;
