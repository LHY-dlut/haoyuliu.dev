import { defineConfig } from 'astro/config';
import tailwindcss from '@tailwindcss/vite';
import remarkMath from 'remark-math';
import rehypeKatex from 'rehype-katex';
import { contrastTransformer } from './src/lib/shiki-contrast.mjs';
export default defineConfig({
  site: 'https://haoyuliu.dev',
  output: 'static',
  vite: { plugins: [tailwindcss()] },
  markdown: {
    remarkPlugins: [remarkMath],
    rehypePlugins: [rehypeKatex],
    shikiConfig: {
      themes: { light: 'vitesse-light', dark: 'vitesse-dark' },
      transformers: [contrastTransformer],
    },
  },
});
