// Optional one-time import of the redistributable exhibition assets.
// The generated media directory ships with the checkout. No input folder is needed to run it.
import { build } from 'vite';
import { createHash } from 'node:crypto';
import { readFile } from 'node:fs/promises';
import { resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const origin = process.argv[2];
if (!origin) throw new Error('Provide the public directory of the original Terra Demos collection');
const output = fileURLToPath(new URL('../examples/gallery/media/', import.meta.url));
const bundled = ['fourier', 'horizon', 'light', 'black-fairway', 'gatebreaker', 'crowd-clash', 'lookout', 'keyframes', 'gi', 'city'];
const scenes = [
  'fox-crossing', 'parcel-switch', 'cloudlift', 'frostgarden', 'canopy-atlas', 'kinetic-foundry',
  'chromatic-ribbons', 'tidal-cell', 'skin', 'herd', 'terrain', 'terrain-raycast', 'reflections',
  'physical-lights', 'spotlight', 'lens-flare', 'instancing', 'instance-picking', 'camera', 'camera-array',
  ...bundled,
];
// Keep covers captured from the current scenes and the bundled collection on re-import.
const rendered = new Set([...bundled, 'cloudlift', 'spotlight', 'tidal-cell'].map(id => 'previews/' + id + '.webp'));
const models = ['alpine-elevation.png', 'canyon-elevation.png', 'fox.glb', 'lion_head.glb',
  'marble_bust_01.glb', 'meadow-base.jpg', 'meadow-normal.jpg', 'rock_moss_set_01.glb',
  'stone-base.jpg', 'stone-normal.jpg'];
const files = [
  ...scenes.map(id => 'previews/' + id + '.webp'),
  ...models.map(name => 'exhibits/' + name),
];

await build({
  configFile: false, publicDir: false,
  build: {
    outDir: output, emptyOutDir: false, copyPublicDir: false,
    rollupOptions: { input: 'gallery-media', output: { entryFileNames: 'index.js' } },
  },
  plugins: [{
    name: 'terra-exhibition-media',
    resolveId(id) { if (id === 'gallery-media') return '\0gallery-media'; },
    async load(id) {
      if (id !== '\0gallery-media') return;
      const records = {};
      for (const file of files) {
        const bytes = await readFile(resolve(rendered.has(file) ? output : origin, file));
        const header = bytes.subarray(0, 4).toString('ascii');
        const ok = file.endsWith('.glb') ? header === 'glTF' : file.endsWith('.png') ?
          bytes.readUInt32BE(0) === 0x89504e47 : file.endsWith('.jpg') ?
          bytes.readUInt16BE(0) === 0xffd8 : header === 'RIFF' && bytes.toString('ascii', 8, 12) === 'WEBP';
        if (!ok) throw new Error('Invalid exhibition asset ' + file);
        records[file] = { bytes: bytes.length, sha256: createHash('sha256').update(bytes).digest('hex') };
        this.emitFile({ type: 'asset', fileName: file, source: bytes });
      }
      this.emitFile({ type: 'asset', fileName: 'manifest.json', source: JSON.stringify(records, null, 2) + '\n' });
      return 'export {}';
    },
    generateBundle(_, bundle) {
      for (const [file, value] of Object.entries(bundle)) if (value.type === 'chunk') delete bundle[file];
    },
  }],
});
