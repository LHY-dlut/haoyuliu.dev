# 发布文章 PDF

把编译好的文件放进 `public/pdf/栏目/语言/文章网址末段.pdf`，然后运行 `npm run build`。无需修改 Markdown。未提供 PDF 或文件为空时，文章页会隐藏下载按钮。中英文独立匹配。

| 文章网址 | PDF 文件 |
| --- | --- |
| `/zh/notes/gaussian/` | `public/pdf/notes/zh/gaussian.pdf` |
| `/en/notes/normal-distribution/` | `public/pdf/notes/en/normal-distribution.pdf` |
| `/zh/essays/margin/` | `public/pdf/essays/zh/margin.pdf` |

## 使用自己的 LaTeX 源文件

按平时的方式编译。只将成品 PDF 复制到对应的目录。可以把 PDF 的公开地址直接发给读者，例如 `/pdf/notes/zh/gaussian.pdf`。更新文章后，手动替换同名 PDF 并重新构建。

## 从 Markdown 排版

示例文章使用 Pandoc 2.12、XeLaTeX 和本目录的模板生成。在项目根目录运行以下命令会覆盖对应的示例 PDF。新文章请先创建目标目录并调整路径及作者名。

```sh
pandoc src/content/notes/zh/gaussian.md --no-highlight --pdf-engine=xelatex --template=latex/article.tex -M "author=刘浩宇" -o public/pdf/notes/zh/gaussian.pdf
```

网站构建只发布成品 PDF，无需在 Cloudflare 上安装 LaTeX。不要将草稿、私密附件或编译中间文件放入 `public/`。

## 双语大模型笔记

在仓库根目录用 `python scripts/build-study-pdfs.py` 重建全参数微调、LoRA、购物 RL 的中英文 PDF。可指定单篇，例如 `python scripts/build-study-pdfs.py lora`。修改 TikZ 后加 `--svg`，同时更新网页上的矢量图。

脚本使用 Python 3.10+、Pillow、Pandoc、XeLaTeX 和本目录的模板，生成 SVG 还需 dvisvgm。中间文件放在 `output/pdf/`，首次会编译插图。网页练习的默认算例写在正文中，离线阅读不依赖脚本。

### 添加一条自测题

在正文中用普通 Markdown 引用写题目和答案。网页会把答案折叠，PDF 会保留整段内容。文末用 `[回到这道题](#ask-01)` 跳回对应位置。

```md
> **面试追问 01** 当有效标签全被忽略时，损失的分母是多少？
>
> 有效标签数是零。训练前应过滤这条样本，或显式处理空批次。
```

英文标签写成 `**Interview 01**`。同一篇笔记的两个语言版本共用题号和 `translationKey`，便于在本机浏览器里继续复习。追加题目时保留旧题号，就可以保留之前勾选的进度。

共用布局的新插图从 `latex/study-diagrams.tex` 引入样式，`\bi{中文}{English}` 切换文字。`en/` 里的入口只需设置 `\studyenglish` 并引入对应的主图文件。
