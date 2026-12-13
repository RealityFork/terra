// Optional regeneration only. The gallery ships the resulting spectrum.
import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { fileURLToPath } from 'node:url';
import { readFile, writeFile } from 'node:fs/promises';
import { analyse, sampleRate, framesPerSecond, bands } from '../examples/gallery/labs/fourier/fft.js';

const assets = new URL('../examples/gallery/assets/', import.meta.url);
const manifest = new URL('manifest.json', assets);
const records = JSON.parse(await readFile(manifest, 'utf8'));
const input = fileURLToPath(new URL('light/neuroglitch-protocol.mp3', assets));
const pcm = execFileSync('ffmpeg', ['-v', 'error', '-i', input, '-ar', String(sampleRate),
  '-ac', '1', '-f', 'f32le', 'pipe:1'], { maxBuffer: 64 * 1024 * 1024, windowsHide: true });
const spectrum = analyse(new Float32Array(pcm.buffer, pcm.byteOffset, pcm.length / 4));
const key = 'light/neuroglitch-fft.bin';
await writeFile(new URL(key, assets), spectrum);
records[key] = { bytes: spectrum.length, sha256: createHash('sha256').update(spectrum).digest('hex') };
await writeFile(manifest, JSON.stringify(records, null, 2) + '\n');
console.log(spectrum.length / bands, 'frames at', framesPerSecond, 'Hz');
