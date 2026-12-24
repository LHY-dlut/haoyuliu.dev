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
