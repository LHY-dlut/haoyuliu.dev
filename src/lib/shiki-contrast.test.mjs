import { test } from 'node:test';
import assert from 'node:assert/strict';
import { ensureContrast, ratio } from './shiki-contrast.mjs';

const rgb = (h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16));

test('low-contrast tokens are raised to AA, good ones untouched', () => {
  for (const c of ['#999999', '#59873a', '#2f798a', '#ab5959', '#a0ada0']) {
    const out = ensureContrast(c, '#eeeae0');
    assert.ok(ratio(rgb(out), rgb('#eeeae0')) >= 4.5, c + ' -> ' + out);
  }
  for (const c of ['#666666', '#80a665', '#4c9a91']) {
    const out = ensureContrast(c, '#221f1b');
    assert.ok(ratio(rgb(out), rgb('#221f1b')) >= 4.5, c + ' -> ' + out);
  }
  assert.equal(ensureContrast('#393a34', '#eeeae0'), '#393a34');
  assert.equal(ensureContrast('#dbd7caee', '#221f1b'), '#dbd7caee');
});
