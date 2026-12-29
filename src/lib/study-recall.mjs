// Store questions as ordinary Markdown quotes. They also work in plain-text
// readers and in the PDF, which prints the complete answers.
export function studyRecall() {
  return (tree) => {
    const ids = new Set();
    for (const quote of tree.children) {
      if (quote.type !== 'blockquote') continue;
      const [question, answer] = quote.children;
      const tag = question?.children?.[0];
      if (question?.type !== 'paragraph' || tag?.type !== 'strong') continue;
      const m = /^(?:面试追问|Interview) (\d\d)$/.exec(tag.children[0]?.value ?? '');
      if (!m) continue;
      const id = 'ask-' + m[1];
      if (ids.has(id)) throw Error('Duplicate study question ' + id);
      if (!answer || question.children.length < 2) throw Error('Incomplete study question ' + id);
      ids.add(id);
      quote.data = { hName: 'details', hProperties: { className: ['recall'], id } };
      question.data = { hName: 'summary' };
      const source = quote.children.at(-1);
      // CSS :only-child ignores text nodes. A sentence with one inline link
      // should retain the same type size as every other answer paragraph.
      if (source.type === 'paragraph' && source.children.length === 1 && source.children[0].type === 'link') {
        source.data = { hProperties: { className: ['recall-source'] } };
      }
    }
  };
}
