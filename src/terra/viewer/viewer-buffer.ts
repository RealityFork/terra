/** Private viewer buffer creator with cleanup when mapped upload fails synchronously. */
export function makeViewerBuffer(
  device: GPUDevice,
  data: Float32Array | Uint32Array,
  usage: GPUBufferUsageFlags,
  label: string,
): GPUBuffer {
  if (data.byteLength === 0) throw new Error(`${label} has no data.`);
  const buffer = device.createBuffer({
    label,
    size: data.byteLength,
    usage,
    mappedAtCreation: true,
  });
  try {
    new Uint8Array(buffer.getMappedRange()).set(
      new Uint8Array(data.buffer, data.byteOffset, data.byteLength),
    );
    buffer.unmap();
    return buffer;
  } catch (error) {
    try { buffer.destroy(); } catch { /* preserve upload failure */ }
    throw error;
  }
}
