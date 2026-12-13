import { createTerraStaticGlbRenderer } from '/engine/terra/render.js';
import { createTerraVfxPlayer } from '/engine/terra/vfx/index.js';
import { mat4, vec3 } from '/engine/math.js';

const status = document.querySelector('#status');
const width = 320;
const height = 224;
// WebGPU requires each padded readback row to be a multiple of 256 bytes.
const bytesPerRow = width * 4;

async function textureFromSprite(device, id, { rect }) {
  const reply = await fetch('/sprite?id=' + encodeURIComponent(id));
  if (!reply.ok) throw new Error('Cannot load ' + id);
  const blob = await reply.blob();
  const image = rect ? await createImageBitmap(blob, ...rect) : await createImageBitmap(blob);
  try {
    const size = [image.width, image.height];
    const texture = device.createTexture({
      size, format: 'rgba8unorm-srgb',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT,
    });
    try {
      device.queue.copyExternalImageToTexture({ source: image }, { texture }, size);
      return texture;
    } catch (error) {
      texture.destroy();
      throw error;
    }
  } finally {
    image.close();
  }
}

function previewFrame(layers) {
  const radius = Math.max(0.5, ...layers.map(layer => {
    const [width, height, depth] = layer.size;
    const extent = layer.shape === 'cylinder'
      ? Math.hypot(width, height / 2, depth)
      : Math.hypot(width, height) / 2;
    const scale = Math.max(1, ...(layer.scale ?? []).map(key => key[1]));
    return Math.hypot(...(layer.offset ?? [])) + Math.hypot(...(layer.velocity ?? [])) * layer.duration +
      (layer.orbit?.radius ?? 0) + extent * scale;
  }));
  const eye = [radius * 1.25, radius * 1.05, radius * 3.0];
  const view = mat4.lookAt(mat4.create(), vec3.fromValues(...eye), vec3.fromValues(0, radius * .16, 0), [0, 1, 0]);
  const query = new URLSearchParams(location.search);
  const requestedZoom = Number(query.get('zoom') ?? 1);
  const zoom = Number.isFinite(requestedZoom) ? Math.min(3, Math.max(.5, requestedZoom)) : 1;
  const fov = 2 * Math.atan(Math.tan(Math.PI / 8) / zoom);
  const projection = mat4.perspectiveZO(mat4.create(), fov, width / height, radius * .05, radius * 10);
  const light = query.get('bg') === 'light';
  return {
    viewProjectionMatrix: mat4.multiply(mat4.create(), projection, view),
    cameraPosition: eye,
    cameraRight: [view[0], view[4], view[8]],
    cameraUp: [view[1], view[5], view[9]],
    backgroundColorLinear: light ? [.44, .5, .59] : [.014, .021, .036],
  };
}

async function render(data) {
  document.querySelector('#name').textContent = data.id;
  document.querySelector('#intent').textContent = data.intent;
  const textures = new Map();
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const renderer = await createTerraStaticGlbRenderer(canvas, { outputColor: 'hdr-reinhard' });
  const device = renderer.device;
  const errors = [];
  device.addEventListener('uncapturederror', error => errors.push(error.error.message));
  const frame = previewFrame(data.variants[0].recipe.layers);
  const target = renderer.createRenderTarget(width, height);
  const readback = device.createBuffer({ size: bytesPerRow * height, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  try {
    for (const [id, sprite] of Object.entries(data.sprites)) textures.set(id, await textureFromSprite(device, id, sprite));
    for (const variant of data.variants) {
      const section = document.createElement('section');
      const title = document.createElement('h2');
      title.textContent = variant.name;
      const frames = document.createElement('div');
      section.append(title, frames);
      document.querySelector('main').append(section);
      const player = createTerraVfxPlayer({ recipes: { effect: variant.recipe }, textures, maxDraws: data.layerBudget });
      for (const [label, time] of Object.entries(variant.review)) {
        player.clear();
        player.spawn('effect', { position: [0, 0, 0] });
        player.advance(time);
        const worldEffects = player.extract(frame);
        renderer.render(frame, { target, sprites: { worldEffects } });
        const encoder = device.createCommandEncoder();
        encoder.copyTextureToBuffer({ texture: target.texture }, { buffer: readback, bytesPerRow }, [width, height]);
        device.queue.submit([encoder.finish()]);
        await readback.mapAsync(GPUMapMode.READ);
        const bytes = new Uint8ClampedArray(readback.getMappedRange()).slice();
        readback.unmap();
        if (target.format === 'bgra8unorm') {
          for (let i = 0; i < bytes.length; i += 4) [bytes[i], bytes[i + 2]] = [bytes[i + 2], bytes[i]];
        }
        const figure = document.createElement('figure');
        const sample = document.createElement('canvas');
        sample.width = width;
        sample.height = height;
        sample.getContext('2d').putImageData(new ImageData(bytes, width, height), 0, 0);
        const caption = document.createElement('figcaption');
        caption.textContent = label + ' · ' + time.toFixed(3) + ' s · ' + worldEffects.length + ' layers';
        figure.append(sample, caption);
        frames.append(figure);
      }
    }
    if (errors.length) throw new Error(errors.join('\n'));
    status.textContent = '';
    status.dataset.state = 'ready';
  } finally {
    readback.destroy();
    target.dispose();
    for (const texture of textures.values()) texture.destroy();
    await renderer.dispose();
    device.destroy();
  }
}

function errorStatus(error) {
  status.textContent = error.message;
  status.dataset.state = 'error';
}

async function renderLive(data) {
  document.querySelector('#name').textContent = data.id;
  document.querySelector('#intent').textContent = data.intent;
  const adapter = await navigator.gpu?.requestAdapter();
  if (!adapter) throw new Error('WebGPU is unavailable. Open this preview in Chrome or Edge with WebGPU enabled.');
  const device = await adapter.requestDevice();
  const textures = new Map();
  const variants = [];
  let animation = 0;
  let closed = false;
  let playing = true;
  let previous;
  let time = 0;
  let speed = 1;
  const cycle = Math.max(...data.variants.map(variant => variant.duration)) + .5;
  const frame = previewFrame(data.variants[0].recipe.layers);
  const main = document.querySelector('main');
  main.classList.add('live');
  const controls = document.querySelector('#controls');
  const toggle = document.querySelector('#toggle');
  const replay = document.querySelector('#replay');
  const rate = document.querySelector('#speed');
  const clock = document.querySelector('#clock');

  async function dispose() {
    if (closed) return;
    closed = true;
    cancelAnimationFrame(animation);
    controls.hidden = true;
    try {
      await Promise.allSettled(variants.map(({ renderer }) => renderer.dispose()));
    } finally {
      for (const texture of textures.values()) texture.destroy();
      device.destroy();
    }
  }

  function restart() {
    for (const { player } of variants) {
      player.clear();
      player.spawn('effect', { position: [0, 0, 0] });
    }
    time = 0;
  }

  function paint() {
    for (const { player, renderer, counter } of variants) {
      const worldEffects = player.extract(frame);
      renderer.render(frame, { sprites: { worldEffects } });
      counter.textContent = worldEffects.length + ' layers';
    }
    clock.value = time.toFixed(2) + ' s';
  }

  function tick(now) {
    if (closed || !playing) return;
    try {
      const delta = previous === undefined ? 0 : Math.min(.1, (now - previous) / 1000) * speed;
      previous = now;
      const next = time + delta;
      if (next >= cycle) restart();
      const advanceBy = next % cycle - time;
      for (const { player } of variants) player.advance(Math.max(0, advanceBy));
      time = next % cycle;
      paint();
      animation = requestAnimationFrame(tick);
    } catch (error) {
      errorStatus(error);
      void dispose();
    }
  }

  try {
    for (const [id, sprite] of Object.entries(data.sprites)) textures.set(id, await textureFromSprite(device, id, sprite));
    for (const variant of data.variants) {
      const panel = document.createElement('section');
      const title = document.createElement('h2');
      title.textContent = variant.name;
      const figure = document.createElement('figure');
      const canvas = document.createElement('canvas');
      canvas.width = width * 2;
      canvas.height = height * 2;
      canvas.setAttribute('aria-label', variant.name + ' live WebGPU preview');
      const counter = document.createElement('figcaption');
      figure.append(canvas, counter);
      panel.append(title, figure);
      main.append(panel);
      const player = createTerraVfxPlayer({ recipes: { effect: variant.recipe }, textures, maxDraws: data.layerBudget });
      const renderer = await createTerraStaticGlbRenderer(canvas, {
        device, outputColor: 'hdr-reinhard', canvasSizing: 'backing-store',
      });
      variants.push({ player, renderer, counter });
    }
    device.addEventListener('uncapturederror', ({ error }) => {
      if (closed) return;
      errorStatus(error);
      void dispose();
    });
    void device.lost.then(info => {
      if (closed) return;
      errorStatus(new Error(info.message || 'WebGPU device lost'));
      void dispose();
    });
    window.addEventListener('pagehide', event => {
      if (!event.persisted) void dispose();
    });
    document.addEventListener('visibilitychange', () => { previous = undefined; });
    toggle.addEventListener('click', () => {
      playing = !playing;
      toggle.textContent = playing ? 'Pause' : 'Play';
      previous = undefined;
      if (playing) animation = requestAnimationFrame(tick);
      else cancelAnimationFrame(animation);
    });
    replay.addEventListener('click', () => {
      restart();
      previous = undefined;
      paint();
    });
    rate.addEventListener('change', () => { speed = Number(rate.value); });
    restart();
    paint();
    controls.hidden = false;
    status.textContent = '';
    status.dataset.state = 'ready';
    animation = requestAnimationFrame(tick);
  } catch (error) {
    await dispose();
    throw error;
  }
}

try {
  const response = await fetch('/brief.json');
  if (!response.ok) throw new Error('Cannot load preview data');
  const data = await response.json();
  const view = new URL(location.href);
  const still = view.searchParams.get('view') === 'frames';
  if (still) view.searchParams.delete('view');
  else view.searchParams.set('view', 'frames');
  const mode = document.querySelector('#mode');
  mode.href = view.href;
  mode.textContent = still ? 'Live preview' : 'Review frames';
  if (still) await render(data);
  else await renderLive(data);
} catch (error) {
  errorStatus(error);
}
