import { enableCopy } from './copy';
import spiral from '../gallery/previews/spiral.jpg';
import caldera from '../gallery/previews/caldera.jpg';

const cover = document.querySelector<HTMLImageElement>('#cover')!;
const play = document.querySelector<HTMLAnchorElement>('#play')!;
const scene = document.querySelector<HTMLAnchorElement>('#scene')!;
const prompt = document.getElementById('prompt')!;
const slides = [
  { id: 'solar', name: 'Solar Knot', alt: cover.alt, image: cover.src, task: prompt.textContent! },
  { id: 'spiral', name: 'Spiral Atlas', alt: 'Spiral arms of a galaxy with a golden core', image: spiral,
    task: 'Read AGENTS.md. Add a top-down camera preset to Spiral Atlas. Pause the flight, switch views and verify that the stars stay aligned with the dust.' },
  { id: 'caldera', name: 'Caldera', alt: 'A glowing volcanic crater at dusk', image: caldera,
    task: 'Read AGENTS.md. Give Caldera a night mode. Keep the lava bright and the ridges visible. Compare both modes from the same camera position.' },
];

let index = 0;
function step(delta: number) {
  index = (index + delta + slides.length) % slides.length;
  const slide = slides[index];
  cover.src = slide.image;
  cover.alt = slide.alt;
  scene.href = play.href = './gallery/#' + slide.id;
  scene.textContent = slide.name + ' ↗';
  document.getElementById('counter')!.textContent = '0' + (index + 1) + ' / 0' + slides.length;
  prompt.textContent = slide.task;
}

document.getElementById('prev')!.onclick = () => step(-1);
document.getElementById('next')!.onclick = () => step(1);
enableCopy();
