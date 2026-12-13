import * as THREE from 'three';
import shipUrl from '../../../assets/ocean/ship.glb?url&no-inline';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { createOcean } from './ocean.js';
import { createSky, sunlight } from './sky.js';
import { createSeaSpectrum, shipSpeed } from './waves.js';
import { createSpray } from './spray.js';

const host = document.querySelector('#scene');
const status = document.querySelector('#status');
const labels = document.documentElement.lang === 'en'
  ? { canvas: '3D view of the galleon', ready: 'Galleon at sea', failed: 'The galleon could not be loaded', pause: 'Pause', resume: 'Resume', webgl: 'This scene requires WebGL 2' }
  : { canvas: 'Трёхмерный вид галеона', ready: 'ГАЛЕОН В МОРЕ', failed: 'МОДЕЛЬ КОРАБЛЯ НЕ ЗАГРУЗИЛАСЬ', pause: 'Пауза', resume: 'Продолжить', webgl: 'ДЛЯ СЦЕНЫ НУЖЕН WEBGL 2' };
const presets = [.28, 1, 1.69];
const views = [
  new THREE.Vector3(53, 15, 43),
  new THREE.Vector3(22, 14, 65),
  new THREE.Vector3(40, 19, -52),
];

function start() {
  const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.16;
  host.append(renderer.domElement);
  renderer.domElement.setAttribute('aria-label', labels.canvas);

  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(44, 1, .3, 9000);
  camera.position.copy(views[0]);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.target.set(0, 11.6, 0);
  controls.enablePan = false;
  controls.enableDamping = true;
  controls.minDistance = 41;
  controls.maxDistance = 137;
  controls.minPolarAngle = .39;
  controls.maxPolarAngle = Math.PI / 2 + .125;

  const sky = createSky();
  sky.onBeforeRender = (_renderer, _scene, activeCamera) => {
    sky.position.setFromMatrixPosition(activeCamera.matrixWorld);
    sky.updateMatrixWorld();
  };
  const floatLinear = renderer.extensions.has('OES_texture_float_linear');
  const spectrum = createSeaSpectrum(floatLinear);
  const ocean = createOcean(spectrum, floatLinear);
  const spray = createSpray(spectrum);
  const uniform = ocean.material.uniforms;
  camera.layers.enable(1);
  scene.add(sky, ocean, spray.points);

  scene.add(new THREE.HemisphereLight(0xcbddee, 0x807068, 2.2));
  const sun = new THREE.DirectionalLight(0xffb87b, 2.45);
  sun.position.copy(sunlight).multiplyScalar(90);
  const fill = new THREE.DirectionalLight(0xffdebd, 1.65);
  fill.position.set(25, 42, 31);
  scene.add(sun, fill);

  const ship = new THREE.Group();
  scene.add(ship);
  new GLTFLoader().load(shipUrl, ({ scene: model }) => {
    ship.add(model);
    status.textContent = labels.ready;
    host.dataset.ship = 'loaded';
  }, undefined, error => {
    status.textContent = labels.failed;
    host.dataset.ship = 'error';
    console.error('Ship GLB:', error);
  });

  function resize() {
    const width = host.clientWidth;
    const height = host.clientHeight;
    const aspect = width / height;
    camera.aspect = aspect;
    camera.fov = aspect < .9 ? 58 : 44;
    camera.filmOffset = aspect < .9 ? 0 : -3.6;
    camera.updateProjectionMatrix();
    renderer.setPixelRatio(Math.min(devicePixelRatio, width > 1800 ? 1.25 : 1.5));
    renderer.setSize(width, height);
    spray.resize(renderer.domElement.height);
    ocean.getRenderTarget().setSize(Math.min(840, Math.round(width * .6)), Math.min(520, Math.round(height * .6)));
  }
  addEventListener('resize', resize);
  resize();

  let targetSea = presets[1];
  let sea = targetSea;
  let paused = false;
  let cameraPreset = null;
  if (camera.aspect < .9) camera.position.multiplyScalar(1.33);
  let time = 0;
  let last = performance.now();
  const destination = new THREE.Vector3();
  const height = spectrum.waterHeight;

  function pressed(buttons, active) {
    for (const button of buttons) button.setAttribute('aria-pressed', String(button === active));
  }
  const seaButtons = document.querySelectorAll('[data-sea]');
  for (const button of seaButtons) button.addEventListener('click', () => {
    targetSea = presets[Number(button.dataset.sea)];
    pressed(seaButtons, button);
  });
  const viewButtons = document.querySelectorAll('[data-view]');
  for (const button of viewButtons) button.addEventListener('click', () => {
    cameraPreset = views[Number(button.dataset.view)];
    pressed(viewButtons, button);
  });
  controls.addEventListener('start', () => {
    cameraPreset = null;
    pressed(viewButtons, null);
  });

  const pause = document.querySelector('#pause');
  pause.addEventListener('click', () => {
    paused = !paused;
    pause.textContent = paused ? labels.resume : labels.pause;
    pause.setAttribute('aria-pressed', String(paused));
  });
  const cinema = document.querySelector('#cinema');
  const restore = document.querySelector('#restore');
  function setCinema(active) {
    document.body.classList.toggle('cinema', active);
    (active ? restore : cinema).focus();
  }
  cinema.addEventListener('click', () => setCinema(true));
  restore.addEventListener('click', () => setCinema(false));
  addEventListener('keydown', event => {
    if (event.key === 'Escape' && document.body.classList.contains('cinema')) setCinema(false);
  });

  function frame(now) {
    const dt = Math.min(.05, Math.max(0, (now - last) * .001));
    last = now;
    if (!paused) time += dt;
    sea = THREE.MathUtils.damp(sea, targetSea, 1.7, dt);
    spectrum.update(time, sea, paused ? 0 : dt);
    const z = time * shipSpeed;
    const bow = height(0, z + 12);
    const stern = height(0, z - 12);
    const port = (height(-3.7, z + 4) + height(-3.7, z - 4)) * .5;
    const starboard = (height(3.7, z + 4) + height(3.7, z - 4)) * .5;
    const lift = (bow + stern + port + starboard) * .25;
    const pitch = -Math.atan2(bow - stern, 24) * .94;
    const roll = Math.atan2(starboard - port, 7.4) * .76;
    const follow = time < .07 ? 1 : 1 - Math.exp(-dt * 3.1);
    ship.position.set(0, THREE.MathUtils.lerp(ship.position.y, lift, follow), z);
    ship.rotation.x = THREE.MathUtils.lerp(ship.rotation.x, pitch, follow);
    ship.rotation.z = THREE.MathUtils.lerp(ship.rotation.z, roll, follow);
    uniform.uTime.value = time;
    uniform.uSea.value = sea;
    uniform.uShip.value.set(0, z);
    uniform.uHullPose.value.set(ship.position.y, ship.rotation.x, ship.rotation.z);

    const advance = z - controls.target.z;
    controls.target.z += advance;
    camera.position.z += advance;
    if (cameraPreset) {
      destination.copy(cameraPreset);
      if (camera.aspect < .9) destination.multiplyScalar(1.33);
      destination.z += z;
      const blend = 1 - Math.exp(-dt * 3.7);
      camera.position.lerp(destination, blend);
      if (camera.position.distanceToSquared(destination) < .03) cameraPreset = null;
    }
    controls.update();
    camera.position.y = Math.max(camera.position.y, 6.2);
    camera.lookAt(controls.target);
    ocean.position.x = Math.round(camera.position.x / 4) * 2;
    ocean.position.z = Math.round((camera.position.z + z) / 4) * 2;
    spray.update(paused ? 0 : dt, sea, ship, camera);
    renderer.render(scene, camera);
    host.dataset.frame = 'rendered';
  }
  renderer.setAnimationLoop(frame);
}
try {
  start();
} catch (error) {
  status.textContent = labels.webgl;
  console.error(error);
}
