import { library } from './cards';

// Existing standalone links keep their native controls. From a standalone page
// the arrows enter the gallery at the adjacent scene, with no second renderer.
if (window.frameElement?.id === 'exhibit') {
  document.body.classList.add('embedded');
  if (window.frameElement.closest('.expanded')) document.body.classList.add('immersive');
  for (const link of document.querySelectorAll<HTMLAnchorElement>('.lesson a[href*="stage.html"]')) {
    const id = new URL(link.href).searchParams.get('demo');
    if (!library.some(item => item.id === id)) continue;
    link.href = './#' + id;
    link.target = '_parent';
  }
} else {
  const toolbar = document.querySelector('.mast, .masthead');
  const current = library.findIndex(item => {
    if (!('page' in item)) return false;
    const url = new URL(item.page, location.href);
    const query = new URLSearchParams(location.search);
    return url.origin === location.origin && url.pathname === location.pathname &&
      url.searchParams.get('demo') === query.get('demo') &&
      (url.searchParams.get('render') === 'meteorites') === (query.get('render') === 'meteorites');
  });
  if (toolbar && current >= 0) {
    const pager = document.createElement('div');
    pager.className = 'standalone-switch';
    for (const step of [-1, 1]) {
      const item = library[(current + step + library.length) % library.length];
      const link = document.createElement('a');
      link.href = './#' + item.id;
      link.title = item.title;
      link.setAttribute('aria-label', step < 0 ? 'Previous scene' : 'Next scene');
      link.textContent = step < 0 ? '‹' : '›';
      pager.append(link);
    }
    const list = document.createElement('a');
    list.href = './#card-' + library[current].id;
    list.textContent = (current + 1) + ' / ' + library.length;
    list.setAttribute('aria-label', 'Show in gallery');
    pager.firstElementChild!.after(list);
    toolbar.firstElementChild!.after(pager);
  }
}
