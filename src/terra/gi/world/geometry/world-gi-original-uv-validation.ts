/** Worker-side bounded validation of detached original geometry payload.
 * Geometry records are [id,indexBase,vertexBase,triangleCount,vertexCount,materialId,0,0]. */
export function validateWorldGiOriginalUvPayload(uv:Float32Array,indices:Uint32Array,geometry:Uint32Array):void {
 if(!(uv instanceof Float32Array)||!(indices instanceof Uint32Array)||!(geometry instanceof Uint32Array)||
    uv.length%2||indices.length%3||!geometry.length||geometry.length%8)throw Error('invalid original UV payload');
 let indexBase=0,vertexBase=0;const ids=new Set<number>();
 for(let i=0;i<geometry.length;i+=8){
  const id=geometry[i]!,ib=geometry[i+1]!,vb=geometry[i+2]!,triangles=geometry[i+3]!,vertices=geometry[i+4]!,material=geometry[i+5]!;
  if(ids.has(id)||id>0x7fffffff||material>4095||ib!==indexBase||vb!==vertexBase||
     geometry[i+6]!==0||geometry[i+7]!==0||!triangles||!vertices||
     indexBase+triangles*3>indices.length||vertexBase+vertices>uv.length/2)throw Error('invalid original geometry metadata');
  ids.add(id);
  for(let j=0;j<triangles*3;j++)if(indices[indexBase+j]!>=vertices)throw Error('original triangle index outside geometry');
  for(let j=0;j<vertices*2;j++)if(!Number.isFinite(uv[vertexBase*2+j]!))throw Error('invalid UV');
  indexBase+=triangles*3;vertexBase+=vertices;
 }
 if(indexBase!==indices.length||vertexBase*2!==uv.length)throw Error('incomplete original UV coverage');
}
