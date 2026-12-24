import type { APIContext } from 'astro';
import { languages, sections } from '../config/site';
import { posts, postUrl } from '../lib/posts';
import { buildSitemap } from '../lib/feeds.mjs';

export async function GET(context: APIContext) {
  const site = context.site!;
  const abs = (p: string) => new URL(p, site).href;
  const pair = (zhPath: string, enPath: string) => [
    { lang: 'zh', href: abs(zhPath) },
    { lang: 'en', href: abs(enPath) },
    { lang: 'x-default', href: abs(zhPath) },
  ];

  const entries = [];
  // Home & section pages
  for (const suffix of ['', ...sections.map((s) => s + '/')]) {
    const alternates = pair('/zh/' + suffix, '/en/' + suffix);
    for (const lang of languages) {
      entries.push({ loc: abs('/' + lang + '/' + suffix), alternates });
    }
  }
  // Articles (with bilingual alternates only when a real translation exists)
  const all = await posts();
  for (const p of all) {
    const { lang, translationKey, date } = p.data;
    const other = lang === 'zh' ? 'en' : 'zh';
    const sibling = all.find(
      (q) => q.collection === p.collection && q.data.translationKey === translationKey && q.data.lang === other,
    );
    const selfUrl = postUrl(p);
    const zhUrl = lang === 'zh' ? selfUrl : sibling ? postUrl(sibling) : selfUrl;
    const alternates = sibling
      ? pair(zhUrl, lang === 'en' ? selfUrl : postUrl(sibling))
      : [{ lang, href: abs(selfUrl) }];
    entries.push({ loc: abs(selfUrl), lastmod: date.toISOString().slice(0, 10), alternates });
  }

  return new Response(buildSitemap(entries), {
    headers: { 'Content-Type': 'application/xml; charset=utf-8' },
  });
}
