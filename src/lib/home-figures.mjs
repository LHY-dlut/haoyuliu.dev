/**
 * Keep the hand-picked cover and captions, then include every other photograph.
 * @param {import('astro:content').CollectionEntry<'figures'>[]} entries
 * @param {import('astro:content').CollectionEntry<'gallery'>[]} photos
 */
export function homeFigures(entries, photos) {
  const remaining = new Map(photos.map((photo) => [photo.id, photo]));
  const figures = [];
  for (const { data } of [...entries].sort((a, b) => a.data.order - b.data.order)) {
    if (!('gallery' in data)) {
      figures.push(data);
      continue;
    }
    // A caption can only claim a published photo once, even after a removal.
    const photo = remaining.get(data.gallery.id);
    if (!photo) continue;
    remaining.delete(photo.id);
    figures.push({ zh: data.zh, en: data.en, gallery: photo });
  }
  for (const photo of [...remaining.values()].sort((a, b) => a.data.order - b.data.order)) {
    figures.push({ zh: photo.data.zh, en: photo.data.en, gallery: photo });
  }
  return figures;
}
