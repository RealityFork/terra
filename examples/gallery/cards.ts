import { scenes, type GalleryEntry } from './catalog';
import { collection, type Exhibit } from './labs/collection';

export type Card = GalleryEntry | Exhibit;
export const exhibits = collection(import.meta.env.MODE === 'collection');
// The first exhibit leads the banner, finder and player. Keep its card for filtered views.
export const featured = exhibits[0]!;
export const library: Card[] = [
  featured, ...scenes.slice(0, 4), ...exhibits.slice(1, 7), ...scenes.slice(4), ...exhibits.slice(7),
];
export function searchable(entry: Card) {
  return [entry.id, entry.title, entry.detail, entry.category, entry.keywords, 'text' in entry ? entry.text : ''].join(' ').toLowerCase();
}
export function matches(text: string, query: string) {
  return query.toLowerCase().trim().split(/\s+/).every(term => text.includes(term));
}
const posters = new Map(exhibits.map(item => [item.id, item.poster]));

const previews = import.meta.glob<string>('./previews/*.jpg', { eager: true, import: 'default' });

export function preview(image: HTMLImageElement, id: string) {
  const src = posters.get(id) ?? previews['./previews/' + id + '.jpg'];
  if (src) image.src = src;
  else image.removeAttribute('src');
}

export function buildCards(container: HTMLElement, filters: HTMLElement, showCode: (entry: Card) => void) {
  const search = library.map(searchable);
  const cards = library.map(scene => {
    const card = document.createElement('article');
    card.className = 'card';
    card.innerHTML = '<a><div class="poster"><img alt=""><span><svg><use href="#play"/></svg></span></div>' +
      '<strong></strong><p></p></a><button type="button" class="square"><svg><use href="#code"/></svg></button>';
    card.id = 'card-' + scene.id;
    card.querySelector('a')!.href = '#' + scene.id;
    card.dataset.player = 'page' in scene ? 'exhibit' : 'core';
    if ('page' in scene && scene.online) {
      const tag = document.createElement('small');
      tag.className = 'scope';
      tag.textContent = 'Online';
      card.querySelector('.poster')!.append(tag);
    }
    const img = card.querySelector('img')!;
    img.loading = 'lazy';
    img.decoding = 'async';
    preview(img, scene.id);
    card.querySelector('strong')!.textContent = scene.title;
    card.querySelector('p')!.textContent = scene.detail;
    const category = document.createElement('span');
    category.className = 'card-category';
    category.textContent = scene.category;
    card.querySelector('a')!.append(category);
    const code = card.querySelector('button')!;
    code.title = 'View ' + scene.title + ' code';
    code.setAttribute('aria-label', code.title);
    code.onclick = () => showCode(scene);
    container.append(card);
    return card;
  });
  const result = document.getElementById('count')!;
  const query = document.querySelector<HTMLInputElement>('#query')!;
  const picker = document.querySelector<HTMLSelectElement>('#category-picker')!;
  const catalog = document.getElementById('catalog')!;
  const categories = ['All', 'Worlds', 'Games', 'Simulation', 'Geometry', 'Animation', 'Lighting', 'Effects', 'Tools', 'Local files'];
  let selection = library;
  function showCatalog() {
    catalog.scrollIntoView({ block: 'start' });
  }
  function filter() {
    const category = picker.value;
    const restricted = category !== 'All' || !!query.value.trim();
    for (const button of filters.children) button.setAttribute('aria-pressed', String(button.textContent === category));
    selection = library.filter((entry, i) => {
      const match = (category === 'All' || entry.category === category) && matches(search[i], query.value);
      // The unfiltered gallery already shows the first scene in its feature.
      cards[i].hidden = !match || (!restricted && entry === featured);
      return match;
    });
    document.getElementById('listing-name')!.textContent = restricted ? 'Results' : 'More scenes';
    result.textContent = String(selection.length - Number(!restricted));
    document.getElementById('empty-results')!.hidden = selection.length !== 0;
  }
  function refresh() {
    filter();
    showCatalog();
  }
  for (const category of categories) {
    picker.add(new Option(category === 'All' ? 'All categories' : category, category));
    const button = document.createElement('button');
    button.textContent = category;
    button.onclick = () => { picker.value = category; refresh(); };
    filters.append(button);
  }
  query.oninput = picker.onchange = refresh;
  document.getElementById('clear-filters')!.onclick = () => {
    query.value = '';
    picker.value = 'All';
    refresh();
    query.focus({ preventScroll: true });
  };
  document.getElementById('browse-scenes')!.onclick = () => {
    showCatalog();
    (picker.offsetWidth ? picker : query).focus({ preventScroll: true });
  };
  const views = document.querySelectorAll<HTMLButtonElement>('.view-mode button');
  function layout(list: boolean) {
    container.classList.toggle('compact', list);
    views.forEach((button, i) => button.setAttribute('aria-pressed', String(i === Number(list))));
  }
  views.forEach((button, i) => {
    button.onclick = () => {
      layout(i === 1);
      try { localStorage.setItem('terra.gallery.view', i === 1 ? 'list' : 'grid'); } catch { /* Storage is optional. */ }
      showCatalog();
    };
  });
  try { layout(localStorage.getItem('terra.gallery.view') === 'list'); } catch { layout(false); }
  filter();
  const target = document.getElementById(location.hash.slice(1));
  if (target?.classList.contains('card')) {
    requestAnimationFrame(() => target.scrollIntoView({ block: 'center' }));
  }
  return (entry: Card) => selection.includes(entry) ? selection : library;
}
