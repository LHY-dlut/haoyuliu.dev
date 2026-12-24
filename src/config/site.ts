export const languages = ['zh', 'en'] as const;
export type Lang = (typeof languages)[number];
export const sections = ['notes', 'essays', 'gallery', 'projects', 'about'] as const;
export const labels = {
  zh: {
    notes: '笔记',
    essays: '随记',
    gallery: '摄影',
    projects: '项目',
    about: '关于',
    home: '首页',
    name: '刘浩宇',
    bio: '大连理工大学应用统计硕士，关注 LLM、Agent、RAG 与数学解题。喜欢摄影与阅读。',
  },
  en: {
    notes: 'Notes',
    essays: 'Essays',
    gallery: 'Gallery',
    projects: 'Projects',
    about: 'About',
    home: 'Home',
    name: 'Haoyu Liu',
    bio: 'Master of Applied Statistics, DLUT. I explore LLMs, agents, RAG and math problems. I also love photography and reading.',
  },
};
export const github = 'https://github.com/LHY-dlut';
export const IMAGE_BASE_URL = '/images/gallery/';
export const imageUrl = (file: string) => IMAGE_BASE_URL.replace(/\/?$/, '/') + file;
export const giscus = {
  // TODO: Enable Discussions and install Giscus, then fill in IDs from giscus.app.
  repo: 'LHY-dlut/haoyuliu.dev',
  repoId: '',
  category: 'Announcements',
  categoryId: '',
};
