export function installReview(prose: HTMLElement) {
  const items = Array.from(prose.querySelectorAll<HTMLDetailsElement>('details.recall'));
  const panel = prose.querySelector('study-review');
  if (!items.length || !panel || panel.childElementCount) return;
  const zh = document.documentElement.lang === 'zh';
  const key = 'study-review-v1/' + prose.dataset.study;
  const ids = items.map((item) => item.id);
  const completed = new Set<string>();
  const marks: HTMLButtonElement[] = [];
  let saved = true;
  try {
    const value: unknown = JSON.parse(localStorage.getItem(key) ?? '[]');
    if (Array.isArray(value)) for (const id of value) if (ids.includes(id)) completed.add(id);
  } catch {
    saved = false;
  }

  const button = (label: string) => {
    const b = document.createElement('button');
    b.type = 'button';
    b.textContent = label;
    b.dataset.pagefindIgnore = '';
    return b;
  };
  const counter = document.createElement('span');
  counter.setAttribute('role', 'status');
  const jump = button(zh ? '复习下一题' : 'Next question');
  const note = document.createElement('small');
  panel.append(counter, jump, note);

  const render = () => {
    const n = completed.size;
    const score = n + ' / ' + items.length;
    counter.textContent = (zh ? '能独立讲出 ' : 'Can explain unaided ') + score;
    jump.textContent = n < items.length
      ? (zh ? '复习下一题' : 'Next question')
      : (zh ? '回看第一题' : 'Revisit question 1');
    note.textContent = saved
      ? (zh ? '先试着回答，再展开核对。标记只保存在此浏览器，中英文共用。'
            : 'Try answering before opening. Marks stay in this browser and carry across languages.')
      : (zh ? '当前浏览器无法保存标记，进度仅在本页有效。'
            : 'Storage is unavailable. Marks last only for this page.');
    items.forEach((item, i) => {
      const marked = completed.has(item.id);
      item.classList.toggle('mastered', marked);
      marks[i].setAttribute('aria-pressed', String(marked));
    });
  };
  const go = (item: HTMLDetailsElement) => {
    item.open = false;
    item.querySelector('summary')?.focus({ preventScroll: true });
    item.scrollIntoView({ block: 'start', behavior: 'instant' });
  };
  const next = (from: number) => {
    for (let i = 1; i <= items.length; i++) {
      const item = items[(from + i) % items.length];
      if (!completed.has(item.id)) return go(item);
    }
    go(items[0]);
  };
  jump.onclick = () => next(-1);
  items.forEach((item, i) => {
    const bar = document.createElement('div');
    bar.className = 'review-actions';
    const mark = button(zh ? '能独立讲出' : 'Can explain unaided');
    const more = button(zh ? '下一题' : 'Next');
    marks.push(mark);
    mark.onclick = () => {
      if (completed.has(item.id)) completed.delete(item.id);
      else completed.add(item.id);
      try {
        localStorage.setItem(key, JSON.stringify([...completed]));
        saved = true;
      } catch { saved = false; }
      render();
    };
    more.onclick = () => {
      const another = items.some((q) => q !== item && !completed.has(q.id));
      if (another) next(i);
      else {
        panel.scrollIntoView({ block: 'center' });
        jump.focus({ preventScroll: true });
      }
    };
    bar.append(mark, more);
    item.append(bar);
  });
  render();
  // Keep answers closed on a review jump so readers can attempt the question.
  prose.querySelectorAll<HTMLAnchorElement>('a[href^="#ask-"]').forEach((link) => {
    link.addEventListener('click', (event) => {
      if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
      const target = items.find((item) => '#' + item.id === link.hash);
      if (target) target.open = false;
    });
  });
  if (location.hash.startsWith('#ask-')) {
    const target = items.find((item) => '#' + item.id === location.hash);
    if (target) requestAnimationFrame(() => go(target));
  }
}
