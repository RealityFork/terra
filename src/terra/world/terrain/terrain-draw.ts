import type { TerraTerrainMesh, TerraTerrainMeshCapacity } from './terrain-clipmap.ts';
import { createStaticRendererGpuLifetime } from '../../renderer/static/static-renderer-gpu-lifetime.ts';
import type { TerraWorldPoint } from '../world-streaming-hierarchy.ts';

const shaderSource = /* wgsl */ `
struct TerrainFrame {
  clipFromWorld : mat4x4f,
  offset : vec4f,
  sunDirection : vec4f,
  sunRadiance : vec4f,
  albedo : vec4f,
  fog : vec4f,
  surface : vec4f,
  cameraPosition : vec4f,
  fogLayer : vec4f,
}
@group(0) @binding(0) var<uniform> frame : TerrainFrame;

struct TerrainVertex {
  @builtin(position) clip : vec4f,
  @location(0) normal : vec3f,
  @location(1) viewDepth : f32,
  @location(2) elevation : f32,
  @location(3) position : vec3f,
}

@vertex
fn terrainVertex(@location(0) position : vec3f, @location(1) normal : vec3f) -> TerrainVertex {
  let relative = position + frame.offset.xyz;
  let clip = frame.clipFromWorld * vec4f(relative, 1);
  return TerrainVertex(clip, normal, clip.w, position.y, relative);
}

// Integral of a uniform layer with a smooth decrease from full density to zero at its ceiling.
fn integratedDensity(height : f32) -> f32 {
  let t = clamp(height, 0.0, 1.0);
  return min(height, 0.0) + t - t * t * t * (1.0 - 0.5 * t);
}

fn fogPath(input : TerrainVertex) -> f32 {
  if (frame.fogLayer.z == 0.0) {
    return max(input.viewDepth, 0.0);
  }

  let ray = input.position - frame.cameraPosition.xyz;
  let start = (frame.cameraPosition.y - frame.fogLayer.x) / frame.fogLayer.y;
  let end = (input.position.y - frame.fogLayer.x) / frame.fogLayer.y;
  let delta = end - start;
  var average = 1.0 - smoothstep(0.0, 1.0, (start + end) * 0.5);
  if (abs(delta) > 0.001) {
    average = (integratedDensity(end) - integratedDensity(start)) / delta;
  }
  return length(ray) * clamp(average, 0.0, 1.0);
}

fn lightTerrain(input : TerrainVertex) -> vec3f {
  let n = normalize(input.normal);
  let cosine = max(dot(n, normalize(frame.sunDirection.xyz)), 0.0);
  var albedo = frame.albedo.rgb;
  if (frame.surface.x > 0.0) {
    let layer = input.elevation / frame.surface.x;
    let strata = smoothstep(-0.5, 0.55, 0.62 * sin(layer) + 0.38 * sin(layer * 2.23));
    let exposed = mix(albedo, frame.surface.yzw, strata);
    albedo = mix(exposed, albedo * 0.78, smoothstep(0.65, 1.0, n.y));
  }
  let shaded = albedo * (vec3f(0.16) + frame.sunRadiance.xyz * (cosine / 3.14159265));
  let transmission = exp(-fogPath(input) * frame.fog.w);
  return mix(frame.fog.xyz, shaded, transmission);
}

@fragment
fn terrainLinear(input : TerrainVertex) -> @location(0) vec4f {
  return vec4f(lightTerrain(input), 1);
}

@fragment
fn terrainDisplay(input : TerrainVertex) -> @location(0) vec4f {
  let linear = clamp(lightTerrain(input), vec3f(0), vec3f(1));
  let srgb = select(1.055 * pow(linear, vec3f(1.0 / 2.4)) - 0.055, 12.92 * linear, linear <= vec3f(0.0031308));
  return vec4f(srgb, 1);
}
`;

const TERRAIN_FRAME_BYTES = 192;

export interface TerraTerrainDrawFrame {
  readonly device: GPUDevice;
  readonly format: GPUTextureFormat;
  readonly viewProjectionMatrix: ArrayLike<number>;
  readonly worldOrigin?: TerraWorldPoint;
  /** Camera position in the same relative coordinates as the view-projection matrix. */
  readonly cameraPosition?: TerraWorldPoint;
  readonly sun?: { readonly direction: ArrayLike<number>; readonly radiance: ArrayLike<number> };
  /** Linear RGB and extinction in inverse world units. Without a layer, use perspective depth fog. */
  readonly fog?: {
    readonly color: TerraWorldPoint;
    readonly density: number;
    /** Absolute elevations. Density is uniform below the base and falls smoothly to zero at the top. */
    readonly layer?: { readonly baseHeight: number; readonly topHeight: number };
  };
}

export interface TerraTerrainDraw {
  readonly gpuBytes: number;
  setMesh(mesh: TerraTerrainMesh | undefined): void;
  /** Record opaque geometry in an existing single-sample color/depth24plus pass. */
  encode(pass: GPURenderPassEncoder, frame: TerraTerrainDrawFrame): number;
  dispose(): Promise<void>;
}

/** Own one fixed GPU mesh allocation reused by all of the terrain's camera windows. */
export function createTerraTerrainDraw(device: GPUDevice, options: {
  readonly capacity: TerraTerrainMeshCapacity;
  readonly baseColor?: TerraWorldPoint;
  /** Optional elevation banding for exposed rock, in terrain height units. */
  readonly strata?: { readonly scale: number; readonly color: TerraWorldPoint };
}): TerraTerrainDraw {
  const { vertices, indices } = options.capacity;
  const baseColor = options.baseColor ?? [.24, .34, .17];
  const vertexBytes = vertices * 24, indexBytes = indices * 4;
  if (![vertices, indices].every(n => Number.isSafeInteger(n) && n > 0 && n <= 0xffffffff) ||
      vertexBytes > device.limits.maxBufferSize || indexBytes > device.limits.maxBufferSize ||
      baseColor.length !== 3 || !baseColor.every(c => Number.isFinite(c) && c >= 0 && c <= 1)) {
    throw new RangeError('Invalid terrain draw capacity or base color');
  }
  const albedo = [...baseColor];
  const strata = options.strata;
  if (strata && (!Number.isFinite(Math.fround(strata.scale)) || Math.fround(strata.scale) <= 0 ||
    strata.color.length !== 3 || !strata.color.every(value => value >= 0 && value <= 1))) {
    throw new RangeError('Terrain strata require a positive scale and linear RGB');
  }
  const lifetime = createStaticRendererGpuLifetime(device);
  const owned: GPUBuffer[] = [];
  function allocate(label: string, size: number, usage: GPUBufferUsageFlags) {
    const buffer = device.createBuffer({ label, size, usage: usage | GPUBufferUsage.COPY_DST });
    owned.push(buffer);
    return buffer;
  }
  try {
    const vertex = allocate('Terra terrain vertices', vertexBytes, GPUBufferUsage.VERTEX);
    const index = allocate('Terra terrain indices', indexBytes, GPUBufferUsage.INDEX);
    const uniform = allocate('Terra terrain frame', TERRAIN_FRAME_BYTES, GPUBufferUsage.UNIFORM);
    const layout = device.createBindGroupLayout({ entries: [{
      binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT,
      buffer: { type: 'uniform', minBindingSize: TERRAIN_FRAME_BYTES },
    }] });
    const pipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [layout] });
    const group = device.createBindGroup({ layout, entries: [{ binding: 0, resource: { buffer: uniform } }] });
    const shader = device.createShaderModule({ code: shaderSource, label: 'Terra terrain' });
    const pipelines = new Map<GPUTextureFormat, GPURenderPipeline>();
    const values = new Float32Array(TERRAIN_FRAME_BYTES / 4);
    if (strata) values.set([strata.scale, ...strata.color], 36);
    let drawn: TerraTerrainMesh | undefined;
    let disposal: Promise<void> | undefined;
    const assertReady = () => {
      if (disposal || lifetime.deviceLost) throw new Error('Terra terrain draw is unavailable');
    };

    return {
      gpuBytes: vertexBytes + indexBytes + TERRAIN_FRAME_BYTES,
      setMesh(mesh) {
        if (mesh === drawn) return;
        assertReady();
        if (mesh) {
          const vertexCount = mesh.vertices.length / 6;
          if (!Number.isInteger(vertexCount) || vertexCount > vertices || mesh.indices.length > indices ||
              mesh.indices.length % 3 || mesh.indices.some(i => i >= vertexCount) ||
              !mesh.origin.every(Number.isFinite)) throw new RangeError('Invalid terrain draw mesh');
          if (mesh.indices.length) {
            device.queue.writeBuffer(vertex, 0, mesh.vertices);
            device.queue.writeBuffer(index, 0, mesh.indices);
          }
        }
        drawn = mesh;
      },
      encode(pass, frame) {
        if (!drawn?.indices.length) return 0;
        assertReady();
        if (frame.device !== device || frame.viewProjectionMatrix.length !== 16) {
          throw new Error('Terrain draw must use the renderer device and a 4×4 camera matrix');
        }
        const format = frame.format;
        let pipeline = pipelines.get(format);
        if (!pipeline) {
          const linear = format === 'rgba16float' || format === 'rgba8unorm-srgb' || format === 'bgra8unorm-srgb';
          if (!linear && format !== 'rgba8unorm' && format !== 'bgra8unorm') throw new RangeError('Unsupported terrain color format');
          pipeline = device.createRenderPipeline({
            label: 'Terra terrain ' + format, layout: pipelineLayout,
            vertex: { module: shader, entryPoint: 'terrainVertex', buffers: [{
              arrayStride: 24, attributes: [
                { shaderLocation: 0, offset: 0, format: 'float32x3' },
                { shaderLocation: 1, offset: 12, format: 'float32x3' },
              ],
            }] },
            fragment: { module: shader, entryPoint: linear ? 'terrainLinear' : 'terrainDisplay', targets: [{ format }] },
            primitive: { topology: 'triangle-list', cullMode: 'back' },
            depthStencil: { format: 'depth24plus', depthWriteEnabled: true, depthCompare: 'less' },
          });
          pipelines.set(format, pipeline);
        }
        values.set(frame.viewProjectionMatrix, 0);
        const offset = frame.worldOrigin;
        values[16] = drawn.origin[0] - (offset?.[0] ?? 0);
        values[17] = drawn.origin[1] - (offset?.[1] ?? 0);
        values[18] = drawn.origin[2] - (offset?.[2] ?? 0);
        values.set(frame.sun?.direction ?? [.32, .8, .45], 20);
        values.set(frame.sun?.radiance ?? [2.4, 2.35, 2.25], 24);
        values.set(albedo, 28);
        const fog = frame.fog;
        if (fog && (!Number.isFinite(Math.fround(fog.density)) || fog.density < 0 || fog.color.length !== 3 ||
          !fog.color.every(value => Number.isFinite(Math.fround(value)) && value >= 0))) {
          throw new RangeError('Terrain fog requires finite non-negative density and RGB');
        }
        values.set(fog ? [...fog.color, fog.density] : [0, 0, 0, 0], 32);
        if (fog?.layer) {
          const { baseHeight, topHeight } = fog.layer;
          const base = baseHeight - (offset?.[1] ?? 0);
          const thickness = topHeight - baseHeight;
          const camera = frame.cameraPosition;
          if (!Number.isFinite(Math.fround(base)) || !Number.isFinite(Math.fround(thickness)) ||
            Math.fround(thickness) <= 0 || !camera || camera.length !== 3 ||
            !camera.every(value => Number.isFinite(Math.fround(value)))) {
            throw new RangeError('Terrain fog layer requires ordered elevations and a finite camera position');
          }
          values.set(camera, 40);
          values.set([base, thickness, 1, 0], 44);
        } else {
          values[46] = 0;
        }
        device.queue.writeBuffer(uniform, 0, values);
        pass.setPipeline(pipeline);
        pass.setBindGroup(0, group);
        pass.setVertexBuffer(0, vertex);
        pass.setIndexBuffer(index, 'uint32');
        pass.drawIndexed(drawn.indices.length);
        return drawn.indices.length / 3;
      },
      dispose() {
        return disposal ??= (async () => {
          drawn = undefined;
          await lifetime.waitForSafeGpuRetirement();
          for (const buffer of owned) buffer.destroy();
          pipelines.clear();
        })();
      },
    };
  } catch (error) {
    for (const buffer of owned) buffer.destroy();
    throw error;
  }
}
