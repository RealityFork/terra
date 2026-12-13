/** Small synthetic modern-RLE RGBE map with one constant Radiance RGB triplet. */
export function syntheticRgbe(): Uint8Array {
  const bytes = [...new TextEncoder().encode('#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 4 +X 8\n')];
  for (let y = 0; y < 4; y++) bytes.push(2,2,0,8, 136,64, 136,96, 136,128, 136,128);
  return new Uint8Array(bytes);
}

/** Independently sum the documented SH basis and XYZ-preserving primaries matrix. */
export function referenceRgbeSh(): Float32Array {
  const source = [64.5 / 256, 96.5 / 256, 128.5 / 256];
  const rgb = [
    1.246741250596391 * source[0]! - 0.041765246554966266 * source[1]!,
    0.9482789226340166 * source[1]!,
    0.011183412053371838 * source[1]! + 0.8974412229975242 * source[2]!,
  ];
  const result = new Float64Array(27);
  for (let y = 0; y < 4; y++) {
    const theta = Math.PI * (y + 0.5) / 4;
    const area = (2 * Math.PI / 8) * (Math.cos(Math.PI * y / 4) - Math.cos(Math.PI * (y + 1) / 4));
    for (let x = 0; x < 8; x++) {
      const phi = 2 * Math.PI * (x + 0.5) / 8 - Math.PI;
      const vx = Math.sin(theta) * Math.cos(phi), vy = Math.cos(theta), vz = Math.sin(theta) * Math.sin(phi);
      const basis = [0.28209479177387814, 0.4886025119029199 * vz, 0.4886025119029199 * vy,
        0.4886025119029199 * vx, 1.0925484305920792 * vx * vz, 1.0925484305920792 * vz * vy,
        0.31539156525252005 * (3 * vy * vy - 1), 1.0925484305920792 * vx * vy,
        0.5462742152960396 * (vx * vx - vz * vz)];
      for (let b = 0; b < 9; b++) for (let c = 0; c < 3; c++) result[b*3+c] += basis[b]! * area * rgb[c]!;
    }
  }
  return new Float32Array(result);
}
