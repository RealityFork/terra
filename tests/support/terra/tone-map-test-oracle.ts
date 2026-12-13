/** CPU reference for the viewer's Reinhard followed by exact sRGB OETF. */
export function terraSrgbOetf(linearValue: number): number {
  if (!Number.isFinite(linearValue)) throw new TypeError('linearValue must be finite');
  const linear = Math.max(linearValue, 0);
  return linear <= 0.0031308
    ? 12.92 * linear
    : 1.055 * Math.pow(linear, 1 / 2.4) - 0.055;
}

export function terraToneMapSrgbChannel(hdrValue: number): number {
  if (!Number.isFinite(hdrValue)) throw new TypeError('hdrValue must be finite');
  const nonnegativeHdr = Math.max(hdrValue, 0);
  const reinhard = nonnegativeHdr / (nonnegativeHdr + 1);
  return terraSrgbOetf(reinhard);
}

export function terraToneMapSrgbRgba(hdr: readonly [number, number, number, number]): [number, number, number, number] {
  return [
    terraToneMapSrgbChannel(hdr[0]),
    terraToneMapSrgbChannel(hdr[1]),
    terraToneMapSrgbChannel(hdr[2]),
    1,
  ];
}
