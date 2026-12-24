import { statSync } from 'node:fs';
import { join } from 'node:path';

/**
 * Resolve a precompiled PDF at build time without requiring TeX on the host.
 * @param {'notes'|'essays'} section
 * @param {'zh'|'en'} lang
 * @param {string} slug
 * @returns {string | undefined}
 */
export function articlePdf(section, lang, slug) {
  const path = '/pdf/' + section + '/' + lang + '/' + slug + '.pdf';
  const file = statSync(join('public', path), { throwIfNoEntry: false });
  return file?.isFile() && file.size > 0 ? path : undefined;
}
