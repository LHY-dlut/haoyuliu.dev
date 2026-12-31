import { defineCollection, reference, z } from 'astro:content';
import { glob } from 'astro/loaders';
import { languages } from './config/site';
const articles = (section: string) =>
  defineCollection({
    loader: glob({ base: './src/content/' + section, pattern: '**/*.md' }),
    schema: z.object({
      title: z.string(),
      description: z.string(),
      lang: z.enum(languages),
      translationKey: z.string().min(1),
      date: z.coerce.date(),
      series: z.string().optional(),
      study: z.boolean().optional(),
    }),
  });
const names = { zh: z.string(), en: z.string() };
const paragraphs = z.array(z.string().trim().min(1)).min(1);
const figure = { zh: z.string().min(1), en: z.string().min(1), order: z.number().int().positive() };
export const collections = {
  notes: articles('notes'),
  essays: articles('essays'),
  figures: defineCollection({
    loader: glob({ base: './src/content/figures', pattern: '*.json' }),
    schema: z.union([
      z.object({
        ...figure,
        illustration: z.enum(['gaussian', 'book']),
        section: z.enum(['notes', 'essays']),
        translationKey: z.string().min(1),
      }),
      z.object({ ...figure, gallery: reference('gallery') }),
      // Standalone images in public/images/figures with a language-relative link.
      z.object({
        ...figure,
        file: z.string().min(1),
        href: z.string().startsWith('/'),
        lineart: z.boolean().optional(),
      }),
    ]),
  }),
  projects: defineCollection({
    loader: glob({ base: './src/content/projects', pattern: '*.json' }),
    schema: z.object({
      ...names,
      order: z.number(),
      repo: z.string(),
      demo: z.string().url().optional(),
    }),
  }),
  gallery: defineCollection({
    loader: glob({ base: './src/content/gallery', pattern: '*.json' }),
    schema: z.object({
      ...names,
      file: z.string().min(1),
      preview: z.string().min(1).optional(),
      ratio: z.string().regex(/^[1-9]\d*:[1-9]\d*$/),
      order: z.number().int().positive(),
      taken: z.string().datetime({ offset: true }),
      location: z.object(names),
      alt: z.object(names),
      story: z.object({ zh: paragraphs, en: paragraphs }),
    }),
  }),
};
