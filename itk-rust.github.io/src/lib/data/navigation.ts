import { CRATES } from './crates';

export interface NavLink {
  href: string;
  label: string;
  blurb?: string;
}

export interface NavSection {
  title: string;
  href: string;
  blurb: string;
  links: NavLink[];
}

export const SECTIONS: NavSection[] = [
  {
    title: 'Documentation',
    href: '/docs/',
    blurb: 'Install it, run it, and learn the model.',
    links: [
      { href: '/docs/install/', label: 'Install', blurb: 'Cargo, Homebrew, APT, Chocolatey, Scoop, and source.' },
      { href: '/docs/quickstart/', label: 'Quick start', blurb: 'From a synthetic scan to a measured segmentation.' },
      { href: '/docs/concepts/', label: 'Concepts', blurb: 'Images, physical space, LPS, and transforms.' },
      { href: '/docs/cli/', label: 'Command line', blurb: 'Every itk subcommand.' },
      { href: '/docs/formats/', label: 'File formats', blurb: 'What is read, what is written, and what is refused.' }
    ]
  },
  {
    title: 'Guides',
    href: '/guides/',
    blurb: 'One task per page.',
    links: [
      { href: '/guides/dicom/', label: 'Convert a DICOM series', blurb: 'From a directory of slices to one volume.' },
      { href: '/guides/segment/', label: 'Segment and measure', blurb: 'Threshold, clean up, label, and compare.' },
      { href: '/guides/register/', label: 'Register two images', blurb: 'Align, save the transform, resample.' }
    ]
  },
  {
    title: 'Crates',
    href: '/crates/',
    blurb: 'A page for every crate in the workspace.',
    links: CRATES.map((c) => ({ href: `/crates/${c.slug}/`, label: c.slug, blurb: c.summary }))
  },
  {
    title: 'Credits',
    href: '/credits/',
    blurb: 'The Insight Toolkit, its authors, and licensing.',
    links: []
  }
];

export const PRIMARY_NAV: NavLink[] = SECTIONS.map((s) => ({ href: s.href, label: s.title }));

/** Every page, in reading order, for previous/next and the sitemap. */
export const ALL_PAGES: NavLink[] = [
  { href: '/', label: 'ITK for Rust' },
  ...SECTIONS.flatMap((s) => [{ href: s.href, label: s.title, blurb: s.blurb }, ...s.links])
];

export interface Neighbors {
  previous?: NavLink;
  next?: NavLink;
}

export function neighborsFor(pathname: string): Neighbors {
  const index = ALL_PAGES.findIndex((page) => page.href === pathname);
  if (index < 0) return {};
  return { previous: ALL_PAGES[index - 1], next: ALL_PAGES[index + 1] };
}
