import { defineCollection, z } from 'astro:content';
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
    }),
  });
const names = { zh: z.string(), en: z.string() };
export const collections = {
  notes: articles('notes'),
  essays: articles('essays'),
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
    schema: z.object({ ...names, file: z.string(), ratio: z.string(), order: z.number() }),
  }),
};
