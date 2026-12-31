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
    role: 'DUT 本硕',
    quote: '赫尔墨斯之鸟乃吾之名，噬吾翼以驭吾心。',
    quoteSource: '《Hellsing》',
    bio: 'DUT 本硕。赫尔墨斯之鸟乃吾之名，噬吾翼以驭吾心。',
  },
  en: {
    notes: 'Notes',
    essays: 'Essays',
    gallery: 'Gallery',
    projects: 'Projects',
    about: 'About',
    home: 'Home',
    name: 'Haoyu Liu',
    role: 'B.S. & M.S., DUT',
    quote: 'The Bird of Hermes is my name, eating my wings to make me tame.',
    quoteSource: 'Hellsing',
    bio: 'B.S. & M.S., DUT. The Bird of Hermes is my name, eating my wings to make me tame.',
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
