import {WORLD_GI_MULTI_TRAVERSAL_WGSL} from './world-gi-bvh-multi-traversal.ts';

/** Instrumented opt-in variant: identical hit/miss/unavailable decisions.
 * Invalid reason codes: 1=other, 3/4/5=tiny outside slab axis x/y/z,
 * 6=small nonzero triangle determinant. Stored in state.material.y, with
 * zero-based range ordinal in .z, detail (node or local triangle) in .w.
 * State.ids carries available instance/geometry/primitive/local-triangle IDs.
 * This does not prove that any accepted intersection is numerically exact. */
function once(source:string,needle:string,replacement:string):string {
 if(source.split(needle).length!==2)throw Error('world GI reason diagnostic shader seam changed');
 return source.replace(needle,replacement);
}
let s=WORLD_GI_MULTI_TRAVERSAL_WGSL;
s=once(s,'if(abs(d)<1e-8){if(o<a||o>b){return 2u;}continue;}',
 'if(abs(d)<1e-8){if(o<a||o>b){return 3u+axis;}continue;}');
s=once(s,'if(box==2u){answer.status=2u;return answer;}if(box==0u){continue;}',
 'if(box>=2u){answer._p0=select(1u,box,box>=3u);answer._p1=nodeId;answer.status=2u;return answer;}if(box==0u){continue;}');
s=once(s,'if(btest==2u){answer.status=2u;return answer;}if(btest==0u){continue;}',
 'if(btest>=2u){answer._p0=select(1u,btest,btest>=3u);answer._p1=id;answer.instanceId=instance.info.y;answer.geometryId=instance.info.z;answer.primitiveId=geometry.primitiveId;answer.status=2u;return answer;}if(btest==0u){continue;}');
s=once(s,'if(determinant!=0.0 && abs(determinant)<1e-8){answer.status=2u;return answer;}',
 'if(determinant!=0.0 && abs(determinant)<1e-8){answer._p0=6u;answer._p1=triId;answer.instanceId=instance.info.y;answer.geometryId=instance.info.z;answer.primitiveId=geometry.primitiveId;answer.triangleId=triId;answer.status=2u;return answer;}');
s=once(s,'if(hit.status==2u){terraMultiUnavailable(index);return;}',
 'if(hit.status==2u){terraMultiUnavailable(index);multiStates[index].material=vec4<u32>(0u,select(1u,hit._p0,hit._p0!=0u),multiParams.info.y,hit._p1);multiStates[index].ids=vec4<u32>(hit.instanceId,hit.geometryId,hit.primitiveId,hit.triangleId);return;}');
export const WORLD_GI_BVH_REASON_DIAGNOSTIC_WGSL=s;
