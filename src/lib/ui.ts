function openSearch(dialog: HTMLDialogElement) {
  dialog.showModal();
  const input = dialog.querySelector('input');
  input?.focus();
  input?.select();
}

// Ctrl/⌘+K toggles search; registered once because document survives page swaps.
document.addEventListener('keydown', (e) => {
  if (!(e.ctrlKey || e.metaKey) || e.key.toLowerCase() !== 'k') return;
  const dialog = document.querySelector<HTMLDialogElement>('#search');
  if (!dialog) return;
  e.preventDefault();
  if (dialog.open) dialog.close();
  else openSearch(dialog);
});

type Hit = { url: string; excerpt: string; meta: { title: string; section?: string } };

document.addEventListener('astro:page-load', () => {
  const html = document.documentElement;
  const zh = html.lang === 'zh';
  document.querySelector('#theme')!.addEventListener('click', () => {
    const theme = html.dataset.theme === 'dark' ? 'light' : 'dark';
    html.dataset.theme = theme;
    try {
      localStorage.setItem('theme', theme);
    } catch {}
    document
      .querySelector<HTMLIFrameElement>('.giscus-frame')
      ?.contentWindow?.postMessage({ giscus: { setConfig: { theme } } }, 'https://giscus.app');
  });
  const dialog = document.querySelector<HTMLDialogElement>('#search')!;
  const input = dialog.querySelector('input')!;
  const results = dialog.querySelector('#results')!;
  document.querySelector('#find')!.addEventListener('click', () => openSearch(dialog));
  dialog.addEventListener('click', (e) => {
    if (e.target === dialog) dialog.close();
  });
  dialog.querySelector('form')!.onsubmit = (e) => {
    if (e.submitter === null) e.preventDefault();
  };
  input.onkeydown = (e) => {
    // Enter/Esc while an IME is composing belongs to the IME, not to us.
    if (e.isComposing || e.keyCode === 229) return;
    if (e.key === 'Escape') {
      e.preventDefault();
      dialog.close();
    }
    if (e.key === 'Enter') {
      e.preventDefault();
      results.querySelector('a')?.click();
    }
  };
  let sequence = 0;
  const loadIndex = async () => {
    const src = '/pagefind/pagefind.js';
    return (await import(/* @vite-ignore */ src)).createInstance();
  };
  let pending: ReturnType<typeof loadIndex> | undefined;
  document.addEventListener(
    'astro:before-swap',
    () => {
      sequence++;
      pending?.then((index) => index.destroy()).catch(() => {});
    },
    { once: true },
  );
  input.oninput = async () => {
    const id = ++sequence,
      query = input.value.trim();
    results.replaceChildren();
    if (!query) return;
    if (dialog.dataset.dev === 'yes') {
      results.textContent = zh ? '请在构建后预览搜索。' : 'Build and preview to search.';
      return;
    }
    try {
      const index = await (pending ??= loadIndex());
      const response = await index.search(query);
      const hits: Hit[] = await Promise.all(
        response.results.slice(0, 8).map((r: { data: () => Promise<Hit> }) => r.data()),
      );
      if (id !== sequence) return;
      if (!hits.length) results.textContent = zh ? '未找到相关内容' : 'No results';
      for (const hit of hits) {
        const a = document.createElement('a');
        a.href = hit.url;
        if (hit.meta.section) {
          const s = document.createElement('span');
          s.textContent = hit.meta.section;
          a.append(s);
        }
        const t = document.createElement('strong');
        t.textContent = hit.meta.title;
        const p = document.createElement('p');
        p.innerHTML = hit.excerpt; // Pagefind escapes page text and only adds <mark>
        a.append(t, p);
        a.addEventListener('click', () => dialog.close());
        results.append(a);
      }
    } catch {
      if (id === sequence) results.textContent = zh ? '搜索暂不可用' : 'Search unavailable';
    }
  };
});
