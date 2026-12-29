// Optional, local illustrations. Each article also works without JavaScript and in print.
const controls = {
  loss: { min: 1, max: 100, value: 20, step: 1, ends: ['1%', '100%'] },
  rank: { min: 2, max: 6, value: 4, step: 1, ends: ['4', '64'] },
  budget: { min: 8, max: 24, value: 15.5, step: 0.5, ends: ['¥8', '¥24'] },
};

class StudyExample extends HTMLElement {
  connectedCallback() {
    const kind = this.getAttribute('kind');
    if (this.childElementCount || (kind !== 'rank' && kind !== 'loss' && kind !== 'budget')) return;
    const zh = this.closest('[lang]')?.getAttribute('lang') === 'zh';
    const { min, max, value, step, ends } = controls[kind];
    const label = {
      loss: zh ? '模型选择「返回」的概率' : 'Probability of choosing Back',
      rank: zh ? '旁路的秩 r' : 'Adapter rank r',
      budget: zh ? '试着改一改预算' : 'Change the budget',
    }[kind];

    this.setAttribute('data-pagefind-ignore', '');
    this.innerHTML = `
      <label>
        <span class="example-line"><span>${label}</span><b></b></span>
        <input type="range" min="${min}" max="${max}" value="${value}" step="${step}" aria-label="${label}">
      </label>
      <div class="example-ends" aria-hidden="true"><span>${ends[0]}</span><span>${ends[1]}</span></div>
      <output aria-live="polite" aria-atomic="true"></output>`;
    const slider = this.querySelector('input')!;
    const current = this.querySelector('b')!;
    const answer = this.querySelector('output')!;
    const update = () => {
      const v = slider.valueAsNumber;
      if (kind === 'loss') {
        const loss = (-Math.log(v / 100)).toFixed(2);
        current.textContent = v + '%';
        answer.textContent = zh
          ? `这一步的交叉熵为 ${loss}。`
          : `Cross-entropy at this position is ${loss}.`;
      } else if (kind === 'rank') {
        const rank = 2 ** v;
        const count = (rank * 8192).toLocaleString('en-US');
        current.textContent = 'r = ' + rank;
        answer.textContent = zh
          ? `训练 ${count} 个参数，相当于原矩阵的 1/${2048 / rank}。`
          : `Train ${count} parameters, or 1/${2048 / rank} of the original matrix.`;
      } else {
        current.textContent = '¥' + v.toFixed(2);
        const messages = zh ? [
          '两款都超支。查清 A 和 B 的实价后，再放弃购买。',
          '只有 B 在预算内。返回列表，核实 B 的 12 元报价后下单。',
          '两款都在预算内。已经核过价的 A 就可以买。',
        ] : [
          'Both exceed the limit. Check both prices before walking away.',
          'Only B fits. Go back, verify the 12 yuan price and buy B.',
          'Either fits. You can buy A at its verified price.',
        ];
        answer.textContent = messages[v < 12 ? 0 : v < 19 ? 1 : 2];
      }
      slider.setAttribute('aria-valuetext', current.textContent);
    };
    slider.addEventListener('input', update);
    update();
  }
}

if (!customElements.get('study-example')) customElements.define('study-example', StudyExample);
