import type { StaticAttribute, StaticPrimitive } from '../gltf/gltf-static-mesh.ts';
import type { StaticSceneGLB } from '../gltf/gltf-static-scene.ts';

// Large glTF faces need interior GI receivers even when their shading geometry
// has no detail. Bisect based on world-space edge length, with one midpoint
// per edge and with the same rule on both sides of a material boundary.
export function refineGiReceivers(scene: StaticSceneGLB, maxEdge: number,
  include?: (primitive: StaticPrimitive) => boolean): StaticSceneGLB {
  if (!Number.isFinite(maxEdge) || maxEdge < .25) throw new RangeError('Invalid GI receiver spacing');
  const instances = new Map<number, Float32Array[]>();
  for (const instance of scene.scene.meshInstances) {
    const list = instances.get(instance.meshIndex) ?? [];
    list.push(instance.node.worldMatrix);
    instances.set(instance.meshIndex, list);
  }
  const maxEdge2 = maxEdge * maxEdge;
  let remainingNewVertices = 100_000;
  let remainingNewTriangles = 85_000;

  const primitives = scene.primitives.map((source): StaticPrimitive => {
    const matrices = instances.get(source.meshIndex);
    // The baked vertex pipeline uses the same indexed normals as the PBR draw.
    if (!matrices || !source.normals || (include && !include(source))) return source;
    const position = source.positions;
    const count = position.length / 3;
    const midpoints = new Map<number, number>();
    const parents: number[] = [];
    const newPositions: number[] = [];
    const out: number[] = [];
    const coordinate = (v: number, axis: number) => v < count ? position[v*3+axis]! : newPositions[(v-count)*3+axis]!;
    function length2(a: number, b: number) {
      const x=coordinate(a,0)-coordinate(b,0), y=coordinate(a,1)-coordinate(b,1), z=coordinate(a,2)-coordinate(b,2);
      let longest=0;
      for(const m of matrices!){
        const dx=m[0]!*x+m[4]!*y+m[8]!*z, dy=m[1]!*x+m[5]!*y+m[9]!*z, dz=m[2]!*x+m[6]!*y+m[10]!*z;
        longest=Math.max(longest,dx*dx+dy*dy+dz*dz);
      }
      return longest;
    }
    const edgeKey = (a: number, b: number) => Math.min(a,b)*2**26+Math.max(a,b);
    function midpoint(a: number, b: number) {
      const key=edgeKey(a,b);
      const existing=midpoints.get(key);
      if(existing!==undefined) return existing;
      if(--remainingNewVertices < 0 || count+parents.length/2 >= 2**26) throw new RangeError('GI receiver vertex budget exceeded');
      const v=count+parents.length/2;
      midpoints.set(key,v);
      for(let i=0;i<3;i++) newPositions.push(Math.fround((coordinate(a,i)+coordinate(b,i))*.5));
      parents.push(a,b);
      return v;
    }
    function split(a: number,b: number,c: number,depth: number): void {
      const ab=length2(a,b), bc=length2(b,c), ca=length2(c,a);
      const longest=Math.max(ab,bc,ca);
      if(longest<=maxEdge2){out.push(a,b,c);return;}
      if(depth===32 || --remainingNewTriangles<0) throw new RangeError('GI receiver triangle budget exceeded');
      if(longest===bc){[a,b,c]=[b,c,a];}else if(longest===ca){[a,b,c]=[c,a,b];}
      const x=midpoint(a,b);
      split(a,x,c,depth+1); split(x,b,c,depth+1);
    }
    for(let i=0;i<source.indices.length;i+=3) split(source.indices[i]!,source.indices[i+1]!,source.indices[i+2]!,0);
    if(!parents.length) return source;
    const vertexCount=count+parents.length/2;
    const positions=new Float32Array(vertexCount*3);
    positions.set(position); positions.set(newPositions,position.length);
    const attributes: Record<string, StaticAttribute> = {};
    for(const [name,attribute] of Object.entries(source.attributes)){
      const width=attribute.componentsPerElement;
      const values=new Float64Array(vertexCount*width);
      values.set(attribute.values);
      for(let i=0;i<parents.length;i+=2){
        const a=parents[i]!*width,b=parents[i+1]!*width,v=(count+i/2)*width;
        for(let axis=0;axis<width;axis++){
          // Tangent handedness is discrete rather than a direction component.
          values[v+axis]=name==='TANGENT'&&axis===3 ? values[a+axis]! : (values[a+axis]!+values[b+axis]!)*.5;
        }
      }
      attributes[name]={...attribute,count:vertexCount,values};
    }
    return {...source,positions,indices:Uint32Array.from(out),normals:Float32Array.from(attributes.NORMAL!.values),attributes};
  });
  return {...scene,primitives};
}
