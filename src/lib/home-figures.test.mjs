import { test } from 'node:test';
import assert from 'node:assert/strict';
import { homeFigures } from './home-figures.mjs';

const sea = { id: 'sea', data: { zh: '海', en: 'Sea', order: 31 } };
const moon = { id: 'moon', data: { zh: '月', en: 'Moon', order: 32 } };
const caption = { order: 3, gallery: { id: 'sea' }, zh: '海边', en: 'By the sea' };

test('new photos use both gallery titles and follow the existing figures in gallery order', () => {
  const cover = { order: 1, illustration: 'gaussian' };
  const standalone = { order: 2, file: 'sketch.webp', href: '/notes/' };
  assert.deepEqual(homeFigures([{ data: standalone }, { data: cover }], [moon, sea]), [
    cover,
    standalone,
    { zh: '海', en: 'Sea', gallery: sea },
    { zh: '月', en: 'Moon', gallery: moon },
  ]);
});

test('the first custom caption by order replaces the title without duplicating a photo', () => {
  const duplicate = { ...caption, order: 4, en: 'Another caption' };
  assert.deepEqual(homeFigures([{ data: duplicate }, { data: caption }], [sea]), [
    { zh: '海边', en: 'By the sea', gallery: sea },
  ]);
});

test('removing a caption restores the title, removing a photo leaves no broken link', () => {
  assert.deepEqual(homeFigures([], [sea]), [{ zh: '海', en: 'Sea', gallery: sea }]);
  assert.deepEqual(homeFigures([{ data: caption }], []), []);
});
