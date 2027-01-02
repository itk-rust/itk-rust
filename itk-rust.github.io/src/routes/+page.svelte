<script lang="ts">
  import { page } from '$app/state';
  import CodeSample from '#lib/components/CodeSample.svelte';
  import LinkCards from '#lib/components/LinkCards.svelte';
  import { SECTIONS } from '#lib/data/navigation.js';
  import { REPO } from '#lib/data/crates.js';

  const sections = SECTIONS.map((s) => ({ href: s.href, label: s.title, blurb: s.blurb }));
  const start = `cargo install itk

itk fake head-ct head.nii.gz        # synthetic data
itk info head.nii.gz --stats
itk filter gaussian head.nii.gz smooth.nrrd --sigma 1`;
</script>

<svelte:head>
  <title>{page.data.title}</title>
</svelte:head>

<div class="home">
  <section class="intro">
    <h1>Medical images in pure Rust</h1>
    <p class="lede">
      Read, write, filter, segment, and register medical images with a set of Rust crates and one
      command, <code>itk</code>.
    </p>
    <p>
      Inspired by the <a href="https://itk.org">Insight Toolkit (ITK)</a>. An independent project:
      not ITK, not affiliated with it, and not a medical device.
    </p>
    <p class="actions">
      <a class="call" href="/docs/quickstart/">Quick start</a>
      <a href={REPO}>Source on GitHub</a>
    </p>
    <p class="release">Version 0.2.0. <a href="/docs/install/">Install options</a></p>
  </section>

  <section>
    <h2>Try it</h2>
    <CodeSample language="sh" code={start} />
  </section>

  <section>
    <h2>What it does</h2>
    <ul>
      <li>NIfTI, NRRD, MetaImage, PNG, VTK, MRC, and more in and out; DICOM series in.</li>
      <li>Smoothing, edges, diffusion, pixel math, resampling, and cropping that respect physical space.</li>
      <li>Thresholds, morphology, region growing, watershed, distance maps, label statistics, Dice.</li>
      <li>Registration with mutual information, many transforms, and ITK transform files.</li>
      <li>Synthetic phantoms, so examples and tests need no patient data.</li>
    </ul>
  </section>

  <section>
    <h2>How much of ITK</h2>
    <p>
      Part of it. Of the 1026 classes in ITK's Python package, 299 are ported, 60 partly, and 500 are
      still to do; the rest have no meaning in Rust. See the
      <a href={REPO + '/blob/main/spec/coverage.md'}>coverage table</a>. The <code>itk</code> command reaches
      only some of the libraries.
    </p>
  </section>

  <section>
    <h2>Explore</h2>
    <LinkCards links={sections} headingLevel={3} />
  </section>
</div>

<style>
  .home {
    max-width: 56rem;
    margin: 0 auto;
    padding: 2rem 1.5rem;
    line-height: 1.7;
  }

  .intro h1 {
    font-size: 2.5rem;
    line-height: 1.15;
    margin: 1rem 0;
  }

  .lede {
    font-size: 1.25rem;
  }

  .actions {
    display: flex;
    flex-wrap: wrap;
    gap: 1rem;
    align-items: center;
  }

  .call {
    padding: 0.5rem 1.125rem;
    border-radius: var(--radius-field, 0.25rem);
    background: var(--color-primary);
    color: var(--color-primary-content);
    text-decoration: none;
    font-weight: 700;
  }

  .release {
    font-size: 0.875rem;
    opacity: 0.75;
  }
</style>
