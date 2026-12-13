/** Compare tightly packed, display-encoded RGBA8 pixels; alpha is excluded. */
export function compareScaleRgbPixels(first: Uint8Array, second: Uint8Array) {
  if (!(first instanceof Uint8Array) || !(second instanceof Uint8Array) ||
      first.length === 0 || first.length !== second.length || first.length % 4 !== 0) {
    throw new RangeError('Pixel inputs must have the same nonzero RGBA8 length');
  }
  let sum = 0, max = 0, changedPixels = 0;
  const pixelCount = first.length / 4;
  for (let i = 0; i < first.length; i += 4) {
    let changed = false;
    for (let channel = 0; channel < 3; channel++) {
      const difference = Math.abs(first[i + channel]! - second[i + channel]!);
      sum += difference;
      max = Math.max(max, difference);
      changed ||= difference !== 0;
    }
    if (changed) changedPixels++;
  }
  return { pixelCount, meanAbsoluteRgbByteDifference: sum / (pixelCount * 3),
    maxAbsoluteRgbByteDifference: max, changedPixels };
}
