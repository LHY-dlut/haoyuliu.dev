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
  document.querySelector('#find')!.addEventListener('click', () => dialog.showModal());
  dialog.addEventListener('click', (e) => {
    if (e.target === dialog) dialog.close();
  });
  dialog.querySelector('form')!.onsubmit = (e) => {
    if (e.submitter === null) e.preventDefault();
  };
  input.onkeydown = (e) => {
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
      const hits = await Promise.all(
        response.results
          .slice(0, 10)
          .map((r: { data: () => Promise<{ url: string; meta: { title: string } }> }) => r.data()),
      );
      if (id !== sequence) return;
      if (!hits.length) results.textContent = zh ? '未找到相关内容' : 'No results';
      for (const hit of hits) {
        const a = document.createElement('a');
        a.href = hit.url;
        a.textContent = hit.meta.title;
        results.append(a);
      }
    } catch {
      if (id === sequence) results.textContent = zh ? '搜索暂不可用' : 'Search unavailable';
    }
  };
});
