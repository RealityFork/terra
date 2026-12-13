import { matches as includesTerms, searchable, preview, library, type Card } from './cards';

// A searchable list of native buttons works with Tab, touch and screen readers.
// The input also supports Up/Down + Enter for a quick keyboard switch.
export function sceneFinder(dialog: HTMLDialogElement, choose: (entry: Card) => void) {
  const input = dialog.querySelector('input')!;
  const list = dialog.querySelector('ul')!;
  const empty = dialog.querySelector('p')!;
  const rows = library.map(scene => {
    const row = document.createElement('li');
    row.innerHTML = '<button><img alt="" loading="lazy" decoding="async"><span><strong></strong><small></small></span>' +
      '<svg aria-hidden="true"><use href="#open"/></svg></button>';
    preview(row.querySelector('img')!, scene.id);
    row.querySelector('strong')!.textContent = scene.title;
    row.querySelector('small')!.textContent = scene.detail;
    row.querySelector('button')!.onclick = () => {
      dialog.close();
      choose(scene);
    };
    list.append(row);
    return { row, scene, search: searchable(scene) };
  });
  let matches = rows;
  let index = 0;
  let current: Card | undefined;
  function highlight(i: number) {
    if (!matches.length) return;
    index = (i + matches.length) % matches.length;
    for (const [j, { row }] of matches.entries()) row.classList.toggle('highlight', j === index);
    matches[index].row.scrollIntoView({ block: 'nearest' });
  }
  function filter() {
    matches = rows.filter(({ row, search }) => {
      row.hidden = !includesTerms(search, input.value);
      return !row.hidden;
    });
    empty.hidden = matches.length > 0;
    const selected = input.value ? -1 : matches.findIndex(item => item.scene === current);
    highlight(Math.max(0,selected));
    if (selected !== -1) matches[selected].row.scrollIntoView({ block: 'center' });
  }
  input.oninput = filter;
  input.onkeydown = event => {
    if (event.key === 'Escape') {
      event.preventDefault();
      event.stopPropagation();
      dialog.close();
      return;
    }
    if (event.key === 'Enter') matches[index]?.row.querySelector('button')?.click();
    else if (event.key === 'ArrowDown') highlight(index + 1);
    else if (event.key === 'ArrowUp') highlight(index - 1);
    else return;
    event.preventDefault();
  };
  return (entry?: Card) => {
    current = entry;
    for (const { row, scene } of rows) {
      if (scene === entry) row.querySelector('button')!.setAttribute('aria-current', 'true');
      else row.querySelector('button')!.removeAttribute('aria-current');
    }
    input.value = '';
    dialog.showModal();
    input.focus();
    filter();
  };
}
