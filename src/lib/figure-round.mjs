// Fisher–Yates, leaving the server-rendered cover first on the initial visit.
export function figureRound(count, previous = -1, random = Math.random) {
  const order = Array.from({ length: count }, (_, i) => i);
  const start = previous === -1 ? 1 : 0;
  for (let i = count - 1; i > start; i--) {
    const j = start + Math.floor(random() * (i - start + 1));
    [order[i], order[j]] = [order[j], order[i]];
  }
  // Avoid showing the last figure again at a round boundary, without retrying.
  if (count > 1 && order[0] === previous) {
    const j = 1 + Math.floor(random() * (count - 1));
    [order[0], order[j]] = [order[j], order[0]];
  }
  return order;
}
