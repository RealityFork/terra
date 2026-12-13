export function enableCopy() {
  for (const button of document.querySelectorAll<HTMLButtonElement>('[data-copy]')) {
    const target = document.getElementById(button.dataset.copy!)!;
    const label = button.textContent;
    let timer: number;
    button.addEventListener('click', async () => {
      try {
        await navigator.clipboard.writeText(target.textContent ?? '');
        button.textContent = 'Copied';
      } catch {
        const range = document.createRange();
        range.selectNodeContents(target);
        window.getSelection()?.removeAllRanges();
        window.getSelection()?.addRange(range);
        button.textContent = 'Select Copy';
      }
      clearTimeout(timer);
      timer = window.setTimeout(() => { button.textContent = label; }, 1800);
    });
  }
}
