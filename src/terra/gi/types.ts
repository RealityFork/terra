/** Static baked GI data. Coefficients are signed, world-space irradiance SH9.
 * Layout: coefficient * 3 + channel, in linear color. */
export type Vec2=readonly [number,number];
export type Vec3=readonly [number,number,number];
export type SH9=Float32Array;

export interface SurfaceSample {
 domainId:number; uv:Vec2; position:Vec3; geometricNormal:Vec3;
 supportRadius:number; coefficients:SH9; gradientU:SH9; gradientV:SH9; sampleCount:number;
}
export interface QuadNode {
 minUV:Vec2; maxUV:Vec2; depth:number; active:boolean;
 children?:readonly [QuadNode,QuadNode,QuadNode,QuadNode];
}
export interface SurfaceDomain {
 triangles:Uint32Array; uvTriangles:Float32Array;
 /** Back-facing domains use -1 to keep the two sides' light fields separate. */
 side?:1|-1;
 quadtree:QuadNode; samples:SurfaceSample[];
}
export interface Patch {domainId:number;minUV:Vec2;maxUV:Vec2;baseLevel:number;firstMip:number;mipCount:number;}
export interface WorldTriangle {
 p0:Vec3;p1:Vec3;p2:Vec3;id:number;
 /** A caller-supplied alpha test. Coordinates are [b0,b1,b2]; false means transparent.
  * For MASK data callers must supply this callback rather than silently treating it as opaque. */
 alphaMask?:(barycentric:Vec3)=>boolean;
}
export interface Ray {origin:Vec3;direction:Vec3;minDistance?:number;maxDistance?:number;}
export interface Hit {triangleId:number;distance:number;barycentric:Vec3;}
export interface ResolvedSurface {triangleId:number;barycentric:Vec3;position:Vec3;geometricNormal:Vec3;}
export const SH_COMPONENTS=27;
export function assertSH9(value:Float32Array):void {
 if(!(value instanceof Float32Array)||value.length!==SH_COMPONENTS||!value.every(Number.isFinite))throw new TypeError('SH9 must contain 27 finite signed float values');
}
