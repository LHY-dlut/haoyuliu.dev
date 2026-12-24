import { test } from 'node:test';
import assert from 'node:assert/strict';
import { escapeXml, buildRss, buildSitemap } from './feeds.mjs';

test('escapeXml escapes XML special characters', () => {
  assert.equal(escapeXml(`A & B < "C" > 'D'`), 'A &amp; B &lt; &quot;C&quot; &gt; &apos;D&apos;');
});

test('buildRss renders valid RSS 2.0 channel and items', () => {
  const xml = buildRss({
    title: '刘浩宇 · Haoyu Liu',
    description: 'Notes & Essays',
    siteUrl: 'https://haoyuliu.dev/zh/',
    feedUrl: 'https://haoyuliu.dev/zh/rss.xml',
    lang: 'zh-CN',
    items: [
      {
        title: 'A < B & C',
        url: 'https://haoyuliu.dev/zh/notes/gaussian/',
        date: '2026-03-18',
        description: 'Desc',
        categories: ['笔记', '概率与统计'],
      },
    ],
  });
  assert.match(xml, /<rss version="2\.0"/);
  assert.match(xml, /<atom:link href="https:\/\/haoyuliu\.dev\/zh\/rss\.xml" rel="self"/);
  assert.match(xml, /<title>A &lt; B &amp; C<\/title>/);
  assert.match(xml, /<category>概率与统计<\/category>/);
});

test('buildSitemap renders loc, lastmod, and hreflang alternates', () => {
  const xml = buildSitemap([
    {
      loc: 'https://haoyuliu.dev/zh/notes/gaussian/',
      lastmod: '2026-03-18',
      alternates: [
        { lang: 'zh', href: 'https://haoyuliu.dev/zh/notes/gaussian/' },
        { lang: 'en', href: 'https://haoyuliu.dev/en/notes/normal-distribution/' },
        { lang: 'x-default', href: 'https://haoyuliu.dev/zh/notes/gaussian/' },
      ],
    },
  ]);
  assert.match(xml, /xmlns:xhtml="http:\/\/www\.w3\.org\/1999\/xhtml"/);
  assert.match(xml, /<lastmod>2026-03-18<\/lastmod>/);
  assert.match(xml, /hreflang="x-default" href="https:\/\/haoyuliu\.dev\/zh\/notes\/gaussian\/"/);
});
