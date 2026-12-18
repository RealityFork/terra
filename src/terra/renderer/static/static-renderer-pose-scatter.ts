// A u32 count followed by 20-byte edits. Scalar WGSL fields avoid vec4 alignment padding.
// The top bit selects the channel. Any storage buffer of vec4s fits in the remaining bits.
const placementBit = 0x80000000;
const wordsPerEdit = 5;
const workgroup = 64;
const code = /* wgsl */ `
struct Edit { targetRow: u32, x: f32, y: f32, z: f32, w: f32 }
struct Changes { count: u32, edits: array<Edit> }
@group(0) @binding(0) var<storage, read> changes: Changes;
@group(0) @binding(1) var<storage, read_write> rotations: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> placements: array<vec4f>;
@compute @workgroup_size(${workgroup})
fn scatter(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= changes.count) { return; }
  let edit = changes.edits[id.x];
  let value = vec4f(edit.x, edit.y, edit.z, edit.w);
  if ((edit.targetRow & 0x80000000u) != 0u) {
    placements[edit.targetRow & 0x7fffffffu] = value;
  } else {
    rotations[edit.targetRow] = value;
  }
}`;

const pipelines = new WeakMap<GPUDevice, GPUComputePipeline>();

export function scatterBytes(rowsPerChannel: number): number {
  return (1 + 2 * rowsPerChannel * wordsPerEdit) * Uint32Array.BYTES_PER_ELEMENT;
}

/** One reusable packet per hierarchy. Allocate its storage only when a frame needs it. */
export class PoseScatter {
  private size = 0;
  private staging?: { words: Uint32Array<ArrayBuffer>; values: Float32Array };
  private gpu?: { pipeline: GPUComputePipeline; group: GPUBindGroup; buffer: GPUBuffer };

  constructor(private readonly bytes: number) {}

  get pending() { return this.size !== 0; }

  append(rows: Uint32Array, length: number, data: Float32Array, placement: boolean) {
    if (!this.staging) {
      const words = new Uint32Array(this.bytes / 4);
      this.staging = { words, values: new Float32Array(words.buffer) };
    }
    const { words, values } = this.staging;
    const channel = placement ? placementBit : 0;
    for (let i = 0; i < length; i++) {
      const row = rows[i]!;
      // Repeated setters already overwrote the CPU mirror. Emit one writer per destination.
      if (i && row === rows[i - 1]) continue;
      const at = 1 + this.size++ * wordsPerEdit;
      const start = row * 4;
      words[at] = row | channel;
      values[at + 1] = data[start]!;
      values[at + 2] = data[start + 1]!;
      values[at + 3] = data[start + 2]!;
      values[at + 4] = data[start + 3]!;
    }
  }

  upload(device: GPUDevice, rotations: GPUBuffer, placements: GPUBuffer) {
    if (!this.pending) return;
    if (!this.gpu) {
      let pipeline = pipelines.get(device);
      if (!pipeline) {
        pipeline = device.createComputePipeline({ label: 'Terra scatter node poses', layout: 'auto',
          compute: { module: device.createShaderModule({ code }), entryPoint: 'scatter' } });
        pipelines.set(device, pipeline);
      }
      const buffer = device.createBuffer({ label: 'Terra sparse node edits', size: this.bytes,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      try {
        const group = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries:
          [buffer, rotations, placements].map((buffer, binding) => ({ binding, resource: { buffer } })) });
        this.gpu = { pipeline, group, buffer };
      } catch (error) {
        buffer.destroy();
        throw error;
      }
    }
    const { words } = this.staging!;
    words[0] = this.size;
    device.queue.writeBuffer(this.gpu.buffer, 0, words.buffer, 0, (1 + this.size * wordsPerEdit) * 4);
  }

  encode(pass: GPUComputePassEncoder) {
    if (!this.pending) return;
    const { pipeline, group } = this.gpu!;
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, group);
    pass.dispatchWorkgroups(Math.ceil(this.size / workgroup));
  }

  clear() { this.size = 0; }
  dispose() { this.gpu?.buffer.destroy(); }
}
