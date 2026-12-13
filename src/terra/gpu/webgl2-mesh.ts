/** Forward mesh pass for WebGL 2. Matrices and vertex attributes are column-major. */
export interface TerraGlMeshData {
  position: Float32Array;
  normal?: Float32Array;
  uv?: Float32Array;
  color?: Float32Array;
  joints?: Float32Array;
  weights?: Float32Array;
  indices?: Uint32Array;
}
export interface TerraGlMesh {
  draw(model: Float32List, options: {
    color: Float32List; opacity: number; alphaTest: number; lit: boolean;
    texture?: WebGLTexture; transparent: boolean; depthWrite: boolean;
    side: 'front' | 'back' | 'both'; start: number; count: number;
    instances?: { matrices: Float32Array; count: number; version: number; key: object };
    skin?: { palette: WebGLTexture; bind: Float32List; inverseBind: Float32List };
  }): void;
  dispose(): void;
}
const vertex = `#version 300 es
precision highp float;
layout(location=0) in vec3 pos;
layout(location=1) in vec3 normal;
layout(location=2) in vec2 uv;
layout(location=3) in vec3 color;
layout(location=4) in vec4 joints;
layout(location=5) in vec4 weights;
layout(location=6) in mat4 instance;
uniform mat4 vp,model,bindPose,inverseBind;
uniform bool skinned,instanced,lit;
uniform highp sampler2D palette;
out vec2 st;
out vec3 tint,n;
mat4 bone(int i) {
  return mat4(texelFetch(palette,ivec2(0,i),0),texelFetch(palette,ivec2(1,i),0),
    texelFetch(palette,ivec2(2,i),0),texelFetch(palette,ivec2(3,i),0));
}
void main() {
  vec4 point=vec4(pos,1.);
  vec3 localNormal=normal;
  if(skinned) {
    mat4 deform=inverseBind*(weights.x*bone(int(joints.x))+weights.y*bone(int(joints.y))+
      weights.z*bone(int(joints.z))+weights.w*bone(int(joints.w)))*bindPose;
    point=deform*point;
    if(lit) localNormal=transpose(inverse(mat3(deform)))*localNormal;
  }
  if(instanced) {
    point=instance*point;
    if(lit) localNormal=transpose(inverse(mat3(instance)))*localNormal;
  }
  gl_Position=vp*(model*point);
  n=lit?transpose(inverse(mat3(model)))*localNormal:vec3(0.,1.,0.);
  tint=color; st=uv;
}`;
const fragment = `#version 300 es
precision highp float;
in vec2 st;
in vec3 tint,n;
uniform sampler2D albedo;
uniform vec3 base,sun;
uniform float opacity,cutoff;
uniform bool textured,lit;
out vec4 result;
void main(){
  vec4 texel=textured?texture(albedo,st):vec4(1.);
  float a=opacity*texel.a;
  if(a<cutoff) discard;
  float light=lit?.42+.85*max(0.,dot(normalize(n)*(gl_FrontFacing?1.:-1.),sun)):1.;
  vec3 rgb=max(base*tint*texel.rgb*light,vec3(0.));
  result=vec4(mix(12.92*rgb,1.055*pow(rgb,vec3(1./2.4))-.055,step(vec3(.0031308),rgb)),a);
}`;

export function createTerraGlMeshPass(gl: WebGL2RenderingContext) {
  const program=gl.createProgram();
  if (!program) throw new Error('Cannot allocate Terra WebGL program');
  try {
    for (const [type, source] of [[gl.VERTEX_SHADER,vertex],[gl.FRAGMENT_SHADER,fragment]] as const) {
      const shader=gl.createShader(type);
      if (!shader) throw new Error('Cannot allocate Terra shader');
      try {
        gl.shaderSource(shader,source);
        gl.compileShader(shader);
        if (!gl.getShaderParameter(shader,gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(shader) || 'Shader compilation failed');
        gl.attachShader(program,shader);
      } finally { gl.deleteShader(shader); }
    }
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program,gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(program) || 'Mesh program link failed');
  } catch (error) { gl.deleteProgram(program); throw error; }
  const locations = new Map<string, WebGLUniformLocation | null>();
  for (const name of ['vp','model','sun','base','opacity','cutoff','lit','textured','albedo','palette','skinned','instanced','bindPose','inverseBind'])
    locations.set(name,gl.getUniformLocation(program,name));
  const u=(name: string)=>locations.get(name)!;
  const meshes=new Set<TerraGlMesh>();
  const streams=new Map<object,{buffer: WebGLBuffer; version:number}>();
  const textures=new Set<WebGLTexture>();
  function texture() {
    const value=gl.createTexture();
    if (!value) throw new Error('Cannot allocate Terra texture');
    textures.add(value);
    return value;
  }
  function releaseTexture(value: WebGLTexture) { textures.delete(value); gl.deleteTexture(value); }
  function releaseInstances(key:object) {
    const stream=streams.get(key);
    if(stream) gl.deleteBuffer(stream.buffer);
    streams.delete(key);
  }
  function mesh(data: TerraGlMeshData): TerraGlMesh {
    const vao=gl.createVertexArray();
    const buffers: WebGLBuffer[]=[];
    gl.bindVertexArray(vao);
    function upload(target:number, values:Float32Array | Uint32Array) {
      const buffer=gl.createBuffer();
      if(!buffer) throw new Error('Cannot allocate Terra vertex buffer');
      buffers.push(buffer);
      gl.bindBuffer(target,buffer);
      gl.bufferData(target,values,gl.STATIC_DRAW);
    }
    for (const [index,values,size] of [[0,data.position,3],[1,data.normal,3],[2,data.uv,2],[3,data.color,3],[4,data.joints,4],[5,data.weights,4]] as const) {
      if (!values) continue;
      upload(gl.ARRAY_BUFFER,values);
      gl.enableVertexAttribArray(index);
      gl.vertexAttribPointer(index,size,gl.FLOAT,false,0,0);
    }
    if(data.indices) upload(gl.ELEMENT_ARRAY_BUFFER,data.indices);
    gl.bindVertexArray(null);
    const result:TerraGlMesh={
      draw(model,o) {
        gl.bindVertexArray(vao);
        if(!data.color) gl.vertexAttrib3f(3,1,1,1);
        if(!data.normal) gl.vertexAttrib3f(1,0,1,0);
        gl.uniformMatrix4fv(u('model'),false,model);
        gl.uniform3fv(u('base'),o.color);
        gl.uniform1f(u('opacity'),o.opacity);
        gl.uniform1f(u('cutoff'),o.alphaTest);
        gl.uniform1i(u('lit'),+o.lit);
        gl.uniform1i(u('textured'),+!!o.texture);
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D,o.texture ?? null);
        gl.uniform1i(u('skinned'),+!!o.skin);
        if(o.skin) {
          gl.activeTexture(gl.TEXTURE1);
          gl.bindTexture(gl.TEXTURE_2D,o.skin.palette);
          gl.uniformMatrix4fv(u('bindPose'),false,o.skin.bind);
          gl.uniformMatrix4fv(u('inverseBind'),false,o.skin.inverseBind);
        }
        gl.uniform1i(u('instanced'),+!!o.instances);
        const count=o.instances?.count ?? 1;
        if(o.instances) {
          const i=o.instances;
          let stream=streams.get(i.key);
          if(!stream){stream={buffer:gl.createBuffer()!,version:-1}; streams.set(i.key,stream);}
          gl.bindBuffer(gl.ARRAY_BUFFER,stream.buffer);
          if(stream.version!==i.version){gl.bufferData(gl.ARRAY_BUFFER,i.matrices,gl.DYNAMIC_DRAW);stream.version=i.version;}
          for(let col=0;col<4;col++){
            gl.enableVertexAttribArray(6+col);
            gl.vertexAttribPointer(6+col,4,gl.FLOAT,false,64,16*col);
            gl.vertexAttribDivisor(6+col,1);
          }
        } else for(let col=0;col<4;col++) gl.disableVertexAttribArray(6+col);
        if(o.transparent) gl.enable(gl.BLEND); else gl.disable(gl.BLEND);
        gl.depthMask(o.depthWrite);
        if(o.side==='both') gl.disable(gl.CULL_FACE);
        else {gl.enable(gl.CULL_FACE);gl.cullFace(o.side==='front'?gl.BACK:gl.FRONT);}
        if(data.indices) gl.drawElementsInstanced(gl.TRIANGLES,o.count,gl.UNSIGNED_INT,o.start*4,count);
        else gl.drawArraysInstanced(gl.TRIANGLES,o.start,o.count,count);
      },
      dispose(){if(!meshes.delete(result))return;gl.deleteVertexArray(vao);for(const b of buffers)gl.deleteBuffer(b);}
    };
    meshes.add(result);
    return result;
  }
  return {
    mesh, releaseTexture, releaseInstances,
    image(source:TexImageSource,flipY:boolean,wrapS:number,wrapT:number,srgb:boolean) {
      const value=texture();
      gl.bindTexture(gl.TEXTURE_2D,value);
      gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL,flipY);
      gl.texImage2D(gl.TEXTURE_2D,0,srgb?gl.SRGB8_ALPHA8:gl.RGBA8,gl.RGBA,gl.UNSIGNED_BYTE,source);
      gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL,false);
      gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_S,wrapS);
      gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_T,wrapT);
      gl.generateMipmap(gl.TEXTURE_2D);
      return value;
    },
    palette(bones:number) {
      const value=texture();
      gl.bindTexture(gl.TEXTURE_2D,value);
      gl.texStorage2D(gl.TEXTURE_2D,1,gl.RGBA32F,4,bones);
      gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MIN_FILTER,gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MAG_FILTER,gl.NEAREST);
      return value;
    },
    pose(value:WebGLTexture, matrices:Float32Array,bones:number){
      gl.bindTexture(gl.TEXTURE_2D,value);
      gl.texSubImage2D(gl.TEXTURE_2D,0,0,0,4,bones,gl.RGBA,gl.FLOAT,matrices);
    },
    begin(width:number,height:number,vp:Float32List,sky:readonly number[],sun:Float32List) {
      gl.viewport(0,0,width,height);gl.depthMask(true);gl.enable(gl.DEPTH_TEST);
      gl.blendFunc(gl.SRC_ALPHA,gl.ONE_MINUS_SRC_ALPHA);
      gl.clearColor(sky[0],sky[1],sky[2],1);gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);
      gl.useProgram(program);gl.uniformMatrix4fv(u('vp'),false,vp);gl.uniform3fv(u('sun'),sun);
      gl.uniform1i(u('palette'),1);gl.uniform1i(u('albedo'),0);
    },
    dispose(){for(const m of meshes)m.dispose();for(const t of textures)releaseTexture(t);for(const k of streams.keys())releaseInstances(k);gl.deleteProgram(program);}
  };
}
