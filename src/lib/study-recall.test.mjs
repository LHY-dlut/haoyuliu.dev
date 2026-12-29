import { test } from 'node:test';
import assert from 'node:assert/strict';
import { studyRecall } from './study-recall.mjs';

const text = (value) => ({ type: 'text', value });
const paragraph = (...children) => ({ type: 'paragraph', children });
const question = (label) => ({
  type: 'blockquote',
  children: [
    paragraph({ type: 'strong', children: [text(label)] }, text(' How?')),
    paragraph(text('Answer.')),
    paragraph(text('Follow-up.')),
  ],
});

test('study questions get stable bilingual anchors and keep their answer blocks', () => {
  for (const label of ['面试追问 07', 'Interview 07']) {
    const block = question(label);
    studyRecall()({ children: [block] });
    assert.equal(block.data.hName, 'details');
    assert.equal(block.data.hProperties.id, 'ask-07');
    assert.equal(block.children[0].data.hName, 'summary');
    assert.equal(block.children[2].children[0].value, 'Follow-up.');
  }
});

test('ordinary prose and ordinary quotes stay untouched', () => {
  const children = [paragraph(text('Interview 07')), question('Discussion'), question('面试追问')];
  const before = structuredClone(children);
  studyRecall()({ children });
  assert.deepEqual(children, before);
});

test('only a separate source link gets the small source type', () => {
  const block = question('Interview 09');
  const link = { type: 'link', url: 'https://example.com/', children: [text('Reference')] };
  block.children[1].children.push(link);
  block.children.push(paragraph(link));
  studyRecall()({ children: [block] });
  assert.equal(block.children[1].data, undefined);
  assert.deepEqual(block.children.at(-1).data.hProperties.className, ['recall-source']);
});

test('missing answers and duplicate anchors fail the content build', () => {
  const one = question('Interview 01');
  const two = question('Interview 01');
  assert.throws(() => studyRecall()({ children: [one, two] }), /Duplicate/);
  const missing = question('面试追问 02');
  missing.children.length = 1;
  assert.throws(() => studyRecall()({ children: [missing] }), /Incomplete/);
});
