---
name: 线稿图skill
description: >-
  Generate refined editorial pen-and-ink line-art illustrations matching the
  haoyuliu.dev Fig. 1 aesthetic (warm #f7f5f0 paper, crisp charcoal #1c1b19
  ink, airy muted #6c655c receding lines, and restrained <5% terracotta
  #9d3c27 accent strokes). Use when the user mentions "线稿图skill", "线稿图",
  "手绘线稿", "Fig. 1 风格", "线条风格手绘图", or asks to turn a photo or scene
  into a minimalist literary blog line-art illustration.
---

# 线稿图 Skill（haoyuliu.dev 暖纸墨线风格）

Generate cohesive, museum-grade fine-line pen-and-ink illustrations modeled on
this blog's cover figures (`src/components/figures/Gaussian.astro` and
`Book.astro`) and the reference gold example in
[`examples/harbor-girl-lineart.jpg`](./examples/harbor-girl-lineart.jpg).

## 1. Visual Style Specification

Strictly preserve these four pillars on every generation:

- **Paper background (`#f7f5f0`)**: Completely flat, uniform warm off-white
  editorial paper. No paper grain noise, no gray wash, no vignette shadow, no
  frame, no border. Distant details must fade gracefully into `#f7f5f0` negative
  space so the artwork floats seamlessly on the blog.
- **Two-tone ink hierarchy**:
  - Foreground subject & primary contours: crisp warm charcoal `#1c1b19`, drawn
    like a fine-nib technical fountain pen or modern literary bookplate.
  - Midground, distance & delicate texture: softer muted taupe-gray `#6c655c`
    with sparse, airy parallel hairlines (echoing the parallel contour sections
    of `Fig. 1`).
- **Restrained terracotta accent (`#9d3c27`, strictly <5% of ink)**:
  - Choose only **1–2 small poetic focal details** to render with `#9d3c27`
    accent lines (e.g., an envelope or pen nib, a distant ship's lower hull, a
    ribbon, a bookmark, a single highlighted curve).
  - Line accents ONLY — never painted color fills, never watercolor washes,
    never skin blush or colored shading.
- **Clean editorial minimalism**:
  - Portraits keep the face luminous and clean with minimal, sensitive fine-line
    features (no heavy cross-hatching on skin, no anime exaggeration).
  - Zero text, zero captions, zero signatures, zero watermarks, zero borders.
  - Default aspect ratio: **16:9 horizontal** (matches the blog's `440:246`
    homepage figure slot) unless the user asks for another ratio.

## 2. Workflow

1. **Determine mode & pick the red accent**:
   - **Photo → Line Art**: Read the user's reference image first. Note pose,
     likeness, hair flow, fabric texture, depth layers, and select 1–2 natural
     details for the `#9d3c27` accent (ideally echoing a red/warm detail in the
     original photo).
   - **Text → Line Art**: Break the scene into a crisp foreground focal subject,
     airy receding midground/background planes, and 1–2 small `#9d3c27` accent
     strokes.
2. **Generate via `image-generator` subagent**:
   - Pass the user's reference image path (if any) and reference the style
     benchmark [`examples/harbor-girl-lineart.jpg`](./examples/harbor-girl-lineart.jpg)
     when helpful.
   - Use the prompt template in Section 3, filling in the bracketed sections
     specifically for the subject.
3. **Visual QA before presenting**:
   - Open the generated image and verify all six checks:
     1. Uniform `#f7f5f0` background with no border, vignette, or muddy wash.
     2. Crisp charcoal `#1c1b19` foreground and lighter `#6c655c` receding lines.
     3. Terracotta `#9d3c27` stays strictly under ~5% and appears as fine lines
        only (no filled color blobs).
     4. Faithful likeness/proportions and clean, unhatched facial skin (for
        portraits).
     5. No stray text, signatures, watermarks, or deformed hands/objects.
     6. Requested aspect ratio (default 16:9).
   - If any check fails, run one targeted revision pass specifying the exact fix
     before returning the result to the user.
4. **Optional blog integration**:
   - Do not modify site files unless the user asks.
   - If the user asks to add the artwork to the homepage figure shuffle, follow
     the `首页骰子` workflow in `README.md`: export to `public/images/figures/`
     and register a JSON entry in `src/content/figures/`.

## 3. Prompt Template

Adapt and pass this brief to the image generator:

```text
Transform [reference image path / scene description] into an exquisite, poetic,
editorial fine-line pen-and-ink illustration matching a warm-paper literary blog
cover figure.

Style & Palette (strictly follow):
- Background: solid, completely uniform warm off-white paper #f7f5f0 (no paper
  grain, no gray wash, no vignette, no border, no frame, no drop shadow). The
  drawing breathes naturally into the #f7f5f0 negative space at the edges.
- Linework: ultra-clean, crisp, refined monoline and lightly varied fountain-pen
  ink drawing in warm charcoal #1c1b19 for foreground contours and muted warm
  gray #6c655c for receding distance and sparse parallel hairlines.
- Signature accent color: muted terracotta clay red #9d3c27 used with extreme
  restraint — ONLY as delicate accent lines on [1–2 chosen small details], while
  95%+ of the illustration remains pure charcoal/gray ink lines on #f7f5f0
  paper. No colored fills, no watercolor washes, no photorealistic shading.

Composition & Subject:
- Aspect ratio: [16:9 horizontal widescreen unless user specifies otherwise].
- Foreground: [faithful portrait likeness / focal subject details, crisp fabric
  or object textures; if portrait, keep facial skin luminous and clean with
  minimal refined ink lines and no dark hatching on skin].
- Midground & Background: [receding architectural / landscape / sea elements
  rendered in airy, light fine contour strokes and sparse parallel horizontal
  lines fading gently into the empty #f7f5f0 sky/paper].
- Cleanliness: no text, no captions, no labels, no signatures, no borders.
```
