import type { APIContext } from 'astro';
import { labels, languages, type Lang } from '../../config/site';
import { posts, postUrl } from '../../lib/posts';
import { buildRss } from '../../lib/feeds.mjs';

export function getStaticPaths() {
  return languages.map((lang) => ({ params: { lang } }));
}

export async function GET(context: APIContext) {
  const lang = context.params.lang as Lang;
  const zh = lang === 'zh';
  const site = context.site!;
  const items = (await posts(lang)).map((p) => ({
    title: p.data.title,
    url: new URL(postUrl(p), site).href,
    date: p.data.date,
    description: p.data.description,
    categories: [labels[lang][p.collection], p.data.series],
  }));
  const xml = buildRss({
    title: zh ? '刘浩宇 · Haoyu Liu' : 'Haoyu Liu',
    description: labels[lang].bio,
    siteUrl: new URL('/' + lang + '/', site).href,
    feedUrl: new URL('/' + lang + '/rss.xml', site).href,
    lang: zh ? 'zh-CN' : 'en',
    items,
  });
  return new Response(xml, { headers: { 'Content-Type': 'application/rss+xml; charset=utf-8' } });
}
