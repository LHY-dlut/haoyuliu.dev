import { getCollection, type CollectionEntry } from 'astro:content';
import type { Lang } from '../config/site';
export type Post = CollectionEntry<'notes'> | CollectionEntry<'essays'>;
export const postUrl = (p: Post) =>
  '/' + p.data.lang + '/' + p.collection + '/' + p.id.split('/').at(-1) + '/';
export async function posts(lang?: Lang) {
  const all = [...(await getCollection('notes')), ...(await getCollection('essays'))];
  return all
    .filter((p) => !lang || p.data.lang === lang)
    .sort((a, b) => +b.data.date - +a.data.date);
}
