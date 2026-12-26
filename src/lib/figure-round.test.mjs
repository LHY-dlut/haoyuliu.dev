import { test } from 'node:test';
import assert from 'node:assert/strict';
import { figureRound } from './figure-round.mjs';

test('opening round starts on the cover and shuffles the other figures', () => {
  assert.deepEqual(figureRound(3, -1, () => 0), [0, 2, 1]);
  assert.deepEqual(figureRound(3, -1, () => 0.99), [0, 1, 2]);
});

test('each subsequent round shows every figure once without repeating the last', () => {
  for (const size of [2, 3, 8]) {
    const all = Array.from({ length: size }, (_, i) => i);
    for (const previous of all) {
      for (const value of [0, 0.3, 0.5, 0.999]) {
        const order = figureRound(size, previous, () => value);
        assert.notEqual(order[0], previous);
        assert.deepEqual(order.sort((a, b) => a - b), all);
      }
    }
  }
});

test('collections too small to shuffle have no extra figures', () => {
  assert.deepEqual(figureRound(0), []);
  assert.deepEqual(figureRound(1, 0), [0]);
});
