// Local transforms and the depth-ordered hierarchy share the same affine representation.
export const crowdPoseWgsl = /* wgsl */ `
struct NodeData {
    matrix: mat4x4<f32>,
    translation: vec4<f32>,
    rotation: vec4<f32>,
    scale: vec4<f32>,
    parent: u32, depth: u32, matrixOnly: u32, pad: u32,
};
struct Channel {
    times: u32, values: u32, count: u32, linear: u32,
    rotation: u32, pad0: u32, pad1: u32, pad2: u32,
};
struct Params {
    nodeCount: u32, jointCount: u32, maxDepth: u32, phases: u32,
    clock: vec4f,
    ranges: vec4f,
};
@group(0) @binding(0) var<storage, read> nodes: array<NodeData>;
@group(0) @binding(1) var<storage, read> channels: array<Channel>;
@group(0) @binding(2) var<storage, read> tracks: array<vec4u>;
@group(0) @binding(3) var<storage, read> keys: array<f32>;
@group(0) @binding(4) var<storage, read> binds: array<mat4x4f>;
@group(0) @binding(5) var<storage, read> jointNodes: array<u32>;
@group(0) @binding(6) var<storage, read_write> palette: array<mat4x4f>;
@group(0) @binding(7) var<storage, read_write> status: array<u32>;
@group(0) @binding(8) var<uniform> params: Params;

var<workgroup> worlds: array<mat3x4f, 256>;
var<workgroup> failed: atomic<u32>;
const NONE: u32 = 0xffffffffu;
const MAX_F32: f32 = 3.4028234663852886e38;

fn finite4(v: vec4f) -> bool { return all(abs(v) <= vec4f(MAX_F32)); }
fn fail() { atomicOr(&failed, 1u); }
fn unit(v: vec4f) -> vec4f {
    let norm = length(v);
    if (!(norm > 0.0) || !finite4(v)) {
        fail();
        return vec4f(0, 0, 0, 1);
    }
    return v / norm;
}
fn tuple(at: u32) -> vec4f { return vec4f(keys[at], keys[at+1u], keys[at+2u], keys[at+3u]); }
fn sample(index: u32, time: f32) -> vec4f {
    let c = channels[index];
    if (c.count == 1u || time <= keys[c.times]) { return tuple(c.values); }
    if (time >= keys[c.times+c.count-1u]) { return tuple(c.values+(c.count-1u)*4u); }
    var low = 0u;
    var high = c.count;
    while (low < high) {
        let mid = (low+high)/2u;
        if (keys[c.times+mid] <= time) { low=mid+1u; } else { high=mid; }
    }
    let left = low-1u;
    let a = tuple(c.values+left*4u);
    if (c.linear == 0u) { return a; }
    let t = (time-keys[c.times+left])/(keys[c.times+low]-keys[c.times+left]);
    let b = tuple(c.values+low*4u);
    if (c.rotation == 0u) { return mix(a, b, t); }
    let qa = unit(a);
    let qb = unit(b);
    let cosine = dot(qa, qb);
    let aligned = select(qb, -qb, cosine < 0.0);
    let angleCos = clamp(abs(cosine), 0.0, 1.0);
    if (angleCos > 0.9995) { return unit(mix(qa, aligned, t)); }
    let theta = acos(angleCos);
    return unit((sin((1.0-t)*theta)*qa+sin(t*theta)*aligned)/sin(theta));
}

fn localMatrix(index: u32, clip: u32, time: f32) -> mat4x4<f32> {
    let node = nodes[index];
    if (node.matrixOnly != 0u) { return node.matrix; }
    let mapping = tracks[clip*params.nodeCount+index];
    var t = node.translation.xyz;
    var q = node.rotation;
    var s = node.scale.xyz;
    if (mapping.x != NONE) { t = sample(mapping.x, time).xyz; }
    if (mapping.y != NONE) { q = unit(sample(mapping.y, time)); }
    if (mapping.z != NONE) { s = sample(mapping.z, time).xyz; }
    q = unit(q);
    let x=q.x; let y=q.y; let z=q.z; let w=q.w;
    let xx=x*x; let yy=y*y; let zz=z*z;
    let xy=x*y; let xz=x*z; let yz=y*z;
    let wx=w*x; let wy=w*y; let wz=w*z;
    return mat4x4<f32>(
        vec4<f32>((1.0-2.0*(yy+zz))*s.x,2.0*(xy+wz)*s.x,2.0*(xz-wy)*s.x,0),
        vec4<f32>(2.0*(xy-wz)*s.y,(1.0-2.0*(xx+zz))*s.y,2.0*(yz+wx)*s.y,0),
        vec4<f32>(2.0*(xz+wy)*s.z,2.0*(yz-wx)*s.z,(1.0-2.0*(xx+yy))*s.z,0),
        vec4<f32>(t,1));
}
fn rows(m: mat4x4<f32>) -> mat3x4<f32> {
    return mat3x4<f32>(
        vec4<f32>(m[0].x,m[1].x,m[2].x,m[3].x),
        vec4<f32>(m[0].y,m[1].y,m[2].y,m[3].y),
        vec4<f32>(m[0].z,m[1].z,m[2].z,m[3].z));
}
fn matrix(r: mat3x4<f32>) -> mat4x4<f32> {
    return mat4x4<f32>(
        vec4<f32>(r[0].x,r[1].x,r[2].x,0),vec4<f32>(r[0].y,r[1].y,r[2].y,0),
        vec4<f32>(r[0].z,r[1].z,r[2].z,0),vec4<f32>(r[0].w,r[1].w,r[2].w,1));
}
fn finiteMatrix(m: mat4x4<f32>) -> bool { return finite4(m[0]) && finite4(m[1]) && finite4(m[2]) && finite4(m[3]); }
fn stable(m: mat4x4<f32>) -> bool {
    let a=m[0].xyz; let b=m[1].xyz; let c=m[2].xyz;
    let extent=max(max(abs(a),abs(b)),abs(c));
    let scale=max(max(extent.x,extent.y),extent.z);
    let determinant=dot(a,cross(b,c));
    return finiteMatrix(m) && scale >= 1e-8 && scale <= 1e12 &&
        determinant > 1e-3*scale*scale*scale && abs(determinant) <= MAX_F32;
}

@compute @workgroup_size(64)
fn pose(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) lane: u32) {
    let clip = group.x / params.phases;
    let phase = f32(group.x % params.phases) / f32(params.phases);
    let range = select(params.ranges.xy, params.ranges.zw, clip == 1u);
    let time = range.x + fract(params.clock.x / range.y + phase) * range.y;
    if (lane == 0u) { atomicStore(&failed, 0u); }
    workgroupBarrier();
    for (var n = lane; n < params.nodeCount; n += 64u) {
        let local = localMatrix(n, clip, time);
        if (!finiteMatrix(local)) { fail(); }
        worlds[n] = rows(local);
    }
    workgroupBarrier();
    for (var depth = 1u; depth <= params.maxDepth; depth++) {
        for (var n = lane; n < params.nodeCount; n += 64u) {
            if (nodes[n].depth == depth) {
                let world = matrix(worlds[nodes[n].parent]) * matrix(worlds[n]);
                if (!finiteMatrix(world)) { fail(); }
                worlds[n] = rows(world);
            }
        }
        workgroupBarrier();
    }
    for (var j = lane; j < params.jointCount; j += 64u) {
        // Output is in the asset scene's space, ready for the instance transform.
        let result = matrix(worlds[jointNodes[j]]) * binds[j];
        if (!stable(result)) { fail(); }
        palette[group.x * params.jointCount + j] = result;
    }
    workgroupBarrier();
    if (lane == 0u) { status[group.x] = atomicLoad(&failed); }
}
`;

export const crowdSkinWgsl = /* wgsl */ `
struct Vertex {
    position: vec4f, normal: vec4f, joints: vec4u, weights: vec4f,
};
struct Deformed { position: vec4f, normal: vec4f };
@group(0) @binding(0) var<storage, read> vertices: array<Vertex>;
@group(0) @binding(1) var<storage, read> palette: array<mat4x4f>;
@group(0) @binding(2) var<storage, read> validity: array<u32>;
@group(0) @binding(3) var<storage, read_write> deformed: array<Deformed>;
@group(0) @binding(4) var<uniform> shape: vec4u;

@compute @workgroup_size(64)
fn skin(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= shape.x) { return; }
    let outputIndex = id.y * shape.x + id.x;
    if (validity[id.y] != 0u) {
        deformed[outputIndex] = Deformed(vec4f(0, 0, 0, -1), vec4f(0, 1, 0, 0));
        return;
    }
    let v = vertices[id.x];
    let offset = id.y * shape.y;
    let blended = palette[offset + v.joints.x] * v.weights.x
        + palette[offset + v.joints.y] * v.weights.y
        + palette[offset + v.joints.z] * v.weights.z
        + palette[offset + v.joints.w] * v.weights.w;
    let a = blended[0].xyz; let b = blended[1].xyz; let c = blended[2].xyz;
    let adjugate = mat3x3f(cross(b, c), cross(c, a), cross(a, b));
    let normal = adjugate * v.normal.xyz * select(-1.0, 1.0, dot(a, cross(b, c)) >= 0.0);
    let valid = dot(normal, normal) > 1e-20;
    deformed[outputIndex] = Deformed(blended * v.position, vec4f(normalize(select(v.normal.xyz, normal, valid)), 0));
}
`;
