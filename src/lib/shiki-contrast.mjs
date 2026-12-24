// Shiki transformer: nudge token colors toward black/white until they reach WCAG AA on our code backgrounds.
const LIGHT_BG = '#eeeae0'; // --bg-elevated (light)
const DARK_BG = '#221f1b'; // --bg-elevated (dark)

const parse = (hex) => {
  let h = hex.slice(1);
  if (h.length <= 4) h = [...h].map((c) => c + c).join('');
  const n = (i) => parseInt(h.slice(i, i + 2), 16);
  return { rgb: [n(0), n(2), n(4)], a: h.length === 8 ? n(6) / 255 : 1 };
};
const lum = (rgb) =>
  rgb
    .map((c) => ((c /= 255) <= 0.03928 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4))
    .reduce((s, c, i) => s + c * [0.2126, 0.7152, 0.0722][i], 0);
export const ratio = (a, b) => {
  const [x, y] = [lum(a), lum(b)].sort((m, n) => n - m);
  return (x + 0.05) / (y + 0.05);
};
const mix = (a, b, t) => a.map((c, i) => Math.round(c + (b[i] - c) * t));
const toHex = (rgb) => '#' + rgb.map((c) => c.toString(16).padStart(2, '0')).join('');

export function ensureContrast(color, bgHex, min = 4.5) {
  const bg = parse(bgHex).rgb;
  const { rgb, a } = parse(color);
  const flat = mix(bg, rgb, a); // composite alpha onto the background
  if (ratio(flat, bg) >= min) return color;
  const target = lum(bg) > 0.18 ? [0, 0, 0] : [255, 255, 255];
  for (let t = 0.02; t <= 1; t += 0.02) {
    const c = mix(flat, target, t);
    if (ratio(c, bg) >= min) return toHex(c);
  }
  return toHex(target);
}

function fix(node) {
  const s = node.properties?.style;
  if (typeof s !== 'string') return;
  node.properties.style = s.replace(
    /(^|;\s*)(color|--shiki-dark)\s*:\s*(#[0-9a-fA-F]{3,8})/g,
    (_, p, k, c) => p + k + ':' + ensureContrast(c, k === 'color' ? LIGHT_BG : DARK_BG),
  );
}

export const contrastTransformer = { name: 'contrast', pre: fix, span: fix };
