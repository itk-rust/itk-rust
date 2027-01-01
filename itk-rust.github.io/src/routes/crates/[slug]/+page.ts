import { error } from '@sveltejs/kit';
import { CRATES } from '#lib/data/crates.js';
import type { EntryGenerator, PageLoad } from './$types';

export const entries: EntryGenerator = () => CRATES.map((c) => ({ slug: c.slug }));

export const load: PageLoad = ({ params }) => {
  const crate = CRATES.find((c) => c.slug === params.slug);
  if (!crate) error(404, 'No such crate');
  return { title: crate.slug, crate };
};
