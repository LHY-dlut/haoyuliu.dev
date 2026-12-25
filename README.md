[![刘浩宇 · Haoyu Liu — 应用统计、数学与摄影。右侧为二维高斯曲面的截线图。](public/og.png)](https://haoyuliu.dev/)

<p align="center">
  <a href="https://haoyuliu.dev/zh/">中文首页</a> ·
  <a href="https://haoyuliu.dev/en/">English</a> ·
  <a href="https://haoyuliu.dev/zh/gallery/">摄影</a> ·
  <a href="https://haoyuliu.dev/zh/projects/">项目</a> ·
  <a href="https://haoyuliu.dev/zh/about/">关于我</a>
</p>

## 选读

**[从一维到多维，理解高斯分布](https://haoyuliu.dev/zh/notes/gaussian/)**　[English](https://haoyuliu.dev/en/notes/normal-distribution/)

首页的那座小山，是我用 43 条截线画出的二维高斯曲面。从正上方看，等高线是一圈圈同心圆。怎样才能把它们拉成倾斜的椭圆？

**[在书页的空白处](https://haoyuliu.dev/zh/essays/margin/)**　[English](https://haoyuliu.dev/en/essays/margin/)

今天从书架上抽出一本旧书，一张车票落在脚边。背面写着一个页码，翻过去，只有铅笔画的一条短线。

[全部笔记](https://haoyuliu.dev/zh/notes/)　·　[全部随记](https://haoyuliu.dev/zh/essays/)　·　[中文 RSS](https://haoyuliu.dev/zh/rss.xml)　·　[English RSS](https://haoyuliu.dev/en/rss.xml)

## 关于本站

我用 Markdown 写作，用霞鹜文楷排中文，用 EB Garamond 排英文。公式由 KaTeX 渲染，部分文章另附适合打印的 [PDF](public/pdf/)。

本站用 Astro 5 和 Tailwind CSS 4 构建，Pagefind 提供中英文全文搜索，静态文件托管在 Cloudflare Workers 上。

<details>
<summary>本地预览与写作</summary>

在仓库根目录安装依赖，启动开发服务器。

```sh
npm ci
npm run dev
```

Pagefind 在构建时生成索引。要体验站内搜索，先构建再预览。

```sh
npm run build
npm run preview
```

笔记和随记分别放在 [notes](src/content/notes/) 和 [essays](src/content/essays/) 下，按 `zh`、`en` 分目录。同一栏目的译文用相同的 `translationKey` 关联，文件名可以不同，参见[中文原稿](src/content/notes/zh/gaussian.md)和[英文译稿](src/content/notes/en/normal-distribution.md)。

[站点配置](src/config/site.ts)　·　[内容字段](src/content.config.ts)　·　[首页插图](src/components/Hero.astro)　·　[PDF 排版与发布](latex/README.md)

</details>
