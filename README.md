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

[站点配置](src/config/site.ts)　·　[内容字段](src/content.config.ts)　·　[首页插图](src/components/RandomFigure.astro)　·　[PDF 排版与发布](latex/README.md)

</details>

<details>
<summary>随记 · 写文章、插入配图、补英文版与发布</summary>

**最快的写法**是在 [中文随记目录](src/content/essays/zh/) 新建一个 `.md` 文件。只写文字或复用摄影页已有的照片，发布时只需提交这个文件。完整图文示例见《一个人的十二月三十一日》的[中文原稿](src/content/essays/zh/december-31.md)、[英文译稿](src/content/essays/en/december-31.md)和[线上效果](https://haoyuliu.dev/zh/essays/december-31/)。

### 1. 新建中文随记

以《傍晚去海边》为例，新建 `src/content/essays/zh/evening-walk.md`，复制下面的内容。示例里的照片已经在站内，可以直接预览。

```markdown
---
title: 傍晚去海边
description: 出门散步的时候，正好赶上了海边的日落。
date: 2026-12-27
lang: zh
translationKey: evening-walk
---

今天出门，只带了一支镜头。

## 海边的日落

![夕阳落在星海湾大桥下，桥塔和悬索映成剪影。](/images/gallery/last-sunset.webp)

拍完这张，我又在海边坐了一会儿。
```

- **文件名**决定网址。用没用过的小写英文和连字符，例如 `evening-walk.md` 对应 `/zh/essays/evening-walk/`。发布后改标题只改 `title`，保留文件名，原链接就能继续用。
- **文章信息**写在文件开头的两道 `---` 之间，五项都要填。`title` 会自动显示为大标题，`description` 是列表摘要。中文稿用 `lang: zh`，`translationKey` 填不含 `.md` 的文件名，方便以后关联译文。
- **发布日期**填在 `date`，格式为 `YYYY-MM-DD`，列表按日期从新到旧排列。拍摄日期可以另写在正文里。**填未来日期也不会定时发布**，推送到 `main` 后文章就会随站点上线，草稿先留在本地。
- **正文**从第二道 `---` 之后开始。段落之间空一行，小标题用 `##`。不需要图片或小标题时直接删去对应行。

### 2. 插入配图

| 照片来源 | 文件在仓库中的位置 | 正文中填写的路径 |
| --- | --- | --- |
| 复用[摄影页大图](public/images/gallery/) | `public/images/gallery/last-sunset.webp` | `/images/gallery/last-sunset.webp` |
| 仅用于这篇随记的新图 | `public/images/essays/evening-walk/shore.webp` | `/images/essays/evening-walk/shore.webp` |

复用照片时选大图，避开 `thumbs/` 缩略图。新图按文章名建目录，放入导出的网页图片即可，无需添加摄影页 JSON。正文路径从 `/images/` 开始，省略 `public`，文件名大小写和扩展名要与磁盘一致。

```markdown
![退潮后，礁石露出水面。](/images/essays/evening-walk/shore.webp)
```

方括号里写画面描述，供读屏软件使用。想让读者看到图注，在图片下方空一行写 `*图注文字*`。正文里没有套链接的图片自动支持点击放大，按 `Esc` 关闭。

<details>
<summary>只有精修 JPG？用 PowerShell 导出随记专用 WebP</summary>

在仓库根目录运行。首次使用先执行 `npm ci`。把精修 JPG 复制到本地的 `output/shore.jpg`（没有 `output/` 就新建），按需改下面的文章名和图片名。脚本自动校正方向，长边最多 2400 像素，移除 EXIF 等元数据。遇到同名文件会停止。原片保留在本地。

```powershell
@'
import sharp from 'sharp';
import { existsSync, mkdirSync } from 'node:fs';
const article = 'evening-walk';
const name = 'shore';
const dir = 'public/images/essays/' + article;
const file = dir + '/' + name + '.webp';
if (existsSync(file)) throw new Error('Already exists: ' + file);
mkdirSync(dir, { recursive: true });
const info = await sharp('output/' + name + '.jpg').rotate()
  .resize({ width: 2400, height: 2400, fit: 'inside', withoutEnlargement: true })
  .webp({ quality: 90 }).toFile(file);
console.log(file.slice('public'.length), info.width + 'x' + info.height);
'@ | node --input-type=module
```

把输出的 `/images/...` 路径复制到 Markdown 图片的圆括号里。多张图片逐张换 `name` 即可。

</details>

<details>
<summary>像《一个人的十二月三十一日》那样控制竖图和横图的显示大小</summary>

用下面的 `<img>` 替换对应的 Markdown 图片行。竖幅 2∶3 用 480 × 720，横幅 3∶2 用 900 × 600。其他比例按原图等比调整，手机上会自动缩小。首张图可直接加载，后续图片加 `loading="lazy"`。

```html
<img src="/images/gallery/happy-day.webp" width="480" height="720" alt="玻璃上写着「祝你今天开心」，窗外是海湾。" decoding="async" />

<img src="/images/gallery/last-sunset.webp" width="900" height="600" alt="夕阳落在星海湾大桥下。" loading="lazy" decoding="async" />
```

</details>

### 3. 补英文版（可选）

可以先发布中文。还没翻译时，点语言切换会看到暂无英文版的提示。以后把中文稿复制到[英文随记目录](src/content/essays/en/)，例如 `src/content/essays/en/evening-walk.md`，按下面的方式改文件开头，再翻译正文、小标题和图片描述。两种语言可以共用图片路径。

```markdown
---
title: An Evening by the Sea
description: I went out for a walk and reached the shore just in time for sunset.
date: 2026-12-27
lang: en
translationKey: evening-walk
---
```

**同一篇的中英文 `translationKey` 必须相同**，即使译文文件名不同也要保留原值。复制旧文章写另一篇随记时，记得换一个新值。

### 4. 预览并发布

在仓库根目录运行 `npm run dev`，按终端显示的端口打开[中文预览](http://localhost:4321/zh/essays/evening-walk/)。把 `evening-walk` 换成实际文件名。检查段落和配图，点图确认能放大。有英文版时，点右上角的语言切换，确认双向都跳到同一篇文章。

按 `Ctrl+C` 停止预览，在 `main` 分支执行以下命令。构建通过后再暂存文件。按实际文件名替换示例路径，有新图或译文时，去掉对应命令前的 `#`。

```powershell
npm run build
git status --short --branch
git add -- src/content/essays/zh/evening-walk.md
# git add -- public/images/essays/evening-walk/shore.webp
# git add -- src/content/essays/en/evening-walk.md
git diff --cached --stat
```

确认暂存区只有本次要发布的文章和新图，且没有漏掉任何配图，再提交并推送。

```sh
git commit -m "Publish An Evening by the Sea"
git push origin main
```

Cloudflare 部署完成后，从[中文随记](https://haoyuliu.dev/zh/essays/)或[英文随记](https://haoyuliu.dev/en/essays/)打开文章，确认图片正常并复制正式链接。首页最新文章、RSS 和站内搜索在构建时自动更新。

</details>

<details>
<summary>摄影作品 · 添加照片、双语简介与发布</summary>

**只改简介**时，打开 [src/content/gallery/](src/content/gallery/) 中对应的 JSON，编辑 `story.zh` 和 `story.en`，然后跳到第 3 步。比如[《星愿》](src/content/gallery/9.json)对应 `9.json`。标题、地点、时间也在同一个文件里。

**新增作品**时，准备一张大图、一张缩略图和一个 JSON。以下用第 10 张《退潮以后》演示。下次添加时，换一个没用过的文件名，并取当前最大的 `order` 加一。所有命令都在仓库根目录运行。

### 1. 准备照片

从修好的成片导出两份 sRGB WebP，保持相同构图和宽高比。建议用小写英文和连字符命名。RAW、修图工程和全尺寸原片留在本地，发布前移除 GPS 等 EXIF 信息。

| 用途 | 示例路径 | 建议长边 |
| --- | --- | --- |
| 点开后查看的大图 | `public/images/gallery/low-tide.webp` | 2400 像素 |
| 摄影列表和首页的缩略图 | `public/images/gallery/thumbs/low-tide.webp` | 960 像素 |

<details>
<summary>手上只有精修 JPG？用 PowerShell 一次生成这两份 WebP</summary>

首次使用先运行 `npm ci` 安装项目依赖。把精修 JPG 复制到仓库的 `output/` 目录（没有就新建，Git 已忽略），命名为 `low-tide.jpg`。以后只需改下面的 `name`，让它与 JPG 文件名一致。脚本使用项目已有的 Sharp，自动校正方向、移除元数据，遇到同名输出会停止。

```powershell
@'
import sharp from 'sharp';
import { existsSync } from 'node:fs';
const name = 'low-tide';
const root = 'public/images/gallery';
const files = [
  [root + '/' + name + '.webp', 2400, 90],
  [root + '/thumbs/' + name + '.webp', 960, 85]
];
for (const [file] of files) {
  if (existsSync(file)) throw new Error('Already exists: ' + file);
}
for (const [file, size, quality] of files) {
  const info = await sharp('output/' + name + '.jpg').rotate()
    .resize({ width: size, height: size, fit: 'inside', withoutEnlargement: true })
    .webp({ quality }).toFile(file);
  console.log(file, info.width + 'x' + info.height);
}
'@ | node --input-type=module
```

</details>

### 2. 填写标题和故事

复制 [9.json](src/content/gallery/9.json) 为 `src/content/gallery/10.json`，或直接使用下面的模板。把示例中的照片信息、日期和两种语言的文字都换成自己的。

```json
{
  "zh": "退潮以后",
  "en": "After the Tide Went Out",
  "order": 10,
  "file": "low-tide.webp",
  "preview": "thumbs/low-tide.webp",
  "ratio": "3:2",
  "taken": "2026-09-12T17:30:00+08:00",
  "location": {
    "zh": "大连 · 星海湾",
    "en": "Xinghai Bay, Dalian"
  },
  "alt": {
    "zh": "退潮后的礁石间，几处浅水映着晚霞。",
    "en": "Small pools among the rocks reflect the evening sky at low tide."
  },
  "story": {
    "zh": [
      "本来是去看日落的。",
      "潮水退了，脚边的每个水洼里都有一小片天空。"
    ],
    "en": [
      "I went to see the sunset.",
      "The tide had gone out, leaving a little patch of sky in every pool at my feet."
    ]
  }
}
```

- **图片**　`file` 和 `preview` 都相对于 [public/images/gallery/](public/images/gallery/)，大小写和扩展名要完全一致。没有缩略图时可删掉整行 `preview`，列表会加载大图。
- **比例**　`ratio` 按成片的宽与高填写。2400 × 1600 填 `"3:2"`，1600 × 2400 填 `"2:3"`，方图填 `"1:1"`。用英文冒号。
- **时间和地点**　`taken` 填拍摄当地时间，保留秒和时区，中国使用 `+08:00`。列表显示日期，点开显示到分钟。`location` 只写愿意公开的地点。
- **文字**　顶层 `zh`、`en` 是标题。`alt` 用一句话描述画面，供屏幕阅读器使用。`story` 写拍摄时的故事，中英文各至少一段。每段用英文双引号包住，段落之间用英文逗号分隔，最后一段后面不加逗号。
- **排序和分享**　`order` 是不重复的正整数，决定作品顺序和分享链接。示例对应 `/zh/gallery/#10`。已分享的作品尽量保留原编号，改动后旧链接可能失效或指向别的照片。

**首页如何展示？** “摄影选集”自动展示 `order` 最小的三张。新增作品不会自动加入首页骰子。想让它随机出现，按下方“首页骰子”里的“复用摄影页已有的作品”新建一份图注，示例第 10 张填 `"gallery": "10"`。这里引用的是 JSON 文件名去掉扩展名，和骰子自己的 `order` 分开填写。

### 3. 预览、检查并发布

运行 `npm run dev`，按终端显示的端口打开[中文预览](http://localhost:4321/zh/gallery/#10)和[英文预览](http://localhost:4321/en/gallery/#10)。把 `#10` 换成实际的 `order`。检查缩略图和大图是否清晰、比例是否正确、时间地点和分段是否准确。点灯箱里的语言切换，确认仍是同一张照片。按 `Esc` 返回列表。

按 `Ctrl+C` 停止预览，运行 `npm run build`。构建通过后，在 `main` 分支执行下列命令。只改简介时，仅暂存相应的 JSON。若还加了骰子图注，一并暂存对应的 `src/content/figures/*.json` 文件。

```sh
git status --short --branch
git add public/images/gallery/low-tide.webp public/images/gallery/thumbs/low-tide.webp src/content/gallery/10.json
git diff --cached --stat
```

确认暂存区只有本次要发布的文件，再提交并推送。

```sh
git commit -m "Add After the Tide Went Out to the gallery"
git push origin main
```

Cloudflare 自动部署完成后，打开[正式摄影页](https://haoyuliu.dev/zh/gallery/)，点开作品，复制地址栏中的链接即可分享。若缩略图正常但放大后仍模糊，单独访问 `/images/gallery/low-tide.webp` 检查大图路径和上传情况。大图加载失败时，灯箱会保留缩略图。

</details>

<details>
<summary>首页骰子 · 添加随机图文、预览与发布</summary>

每条图文对应 [src/content/figures/](src/content/figures/) 下的一个 JSON 文件。新增时按图片来源选择下面一种方式，保存后就会加入随机展示。

### 添加一张首页专用图片

1. 把图片放进 `public/images/figures/`，第一次使用时新建这个目录。例如 `public/images/figures/dalian-sea.webp`。
2. 新建 `src/content/figures/dalian-sea.json`，填入中英文图注、图片文件名和点击后的去向。

```json
{
  "order": 6,
  "zh": "在大连，离海很近。",
  "en": "In Dalian, the sea is never far away.",
  "file": "dalian-sea.webp",
  "href": "/gallery/"
}
```

- `file` 只填文件名，包含扩展名，大小写要与实际文件一致。首页按 3:2 居中裁切，建议使用 1500 × 1000 像素的彩色横图。桌面端的黑白和悬停显色效果由网页处理。
- `href` 填站内路径，例如 `/gallery/`、`/notes/`、`/essays/`、`/projects/` 或 `/about/`。网站自动加上 `/zh` 或 `/en`。这张图片只在首页展示，点击会前往指定页面。

### 复用摄影页已有的作品

例如要展示[《独钓》](src/content/gallery/1.json)，只需新建 `src/content/figures/angler.json`，不用复制图片。点击图片会直接打开摄影页中这张作品的灯箱。

```json
{
  "order": 7,
  "zh": "隔着玻璃，也看得清鱼线。",
  "en": "I could even see the line.",
  "gallery": "1"
}
```

`gallery` 填 [src/content/gallery/](src/content/gallery/) 中文件名去掉 `.json` 后的部分，保留引号。例如 `1.json` 对应 `"1"`。这种写法省去 `file` 和 `href`。

### 修改、排序与删除

- **改图注**　直接编辑对应 JSON 的 `zh` 和 `en`，两项都要填写，建议各写一句短话。
- **换首图**　`order` 使用不重复的正整数。数值最小的图会在首次打开首页时展示，其余图随机出现。若想保留高斯图作为首图，让 [gaussian.json](src/content/figures/gaussian.json) 继续排在第一位。
- **撤下图文**　删除 `src/content/figures/` 中对应的 JSON 即可。复用的摄影作品仍会保留在摄影页。

### 预览与发布

在仓库根目录运行 `npm run dev`，按终端显示的地址打开[中文首页](http://localhost:4321/zh/)和[英文首页](http://localhost:4321/en/)。点几次骰子，检查新图的裁切、两种语言的图注和点击后的去向。按 `Ctrl+C` 停止预览，再运行 `npm run build`。

构建通过后，在 `main` 分支只暂存本次改动的文件。以下命令以新增大连海边照片为例。复用已发布的摄影作品时，只需暂存对应的 JSON，例如 `git add src/content/figures/angler.json`。

```sh
git add public/images/figures/dalian-sea.webp src/content/figures/dalian-sea.json
git diff --cached --stat
git commit -m "Add Dalian seaside to homepage figures"
git push origin main
```

推送后 Cloudflare 会自动构建并发布。部署完成后，到[正式首页](https://haoyuliu.dev/zh/)点骰子，确认新图文已出现。

</details>
