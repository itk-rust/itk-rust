<script lang="ts">
  import DocPage from '#lib/components/DocPage.svelte';
  import CodeSample from '#lib/components/CodeSample.svelte';
  import { REPO } from '#lib/data/crates.js';

  let { data } = $props();
  const crate = $derived(data.crate);
</script>

<DocPage lede={crate.summary}>
  <h2 id="add">Add it</h2>
  <CodeSample language="sh" code={`cargo add ${crate.slug}`} />
  <p><a href={`https://crates.io/crates/${crate.slug}`}>{crate.slug} on crates.io</a></p>

  <h2 id="provides">What it provides</h2>
  <ul>
    {#each crate.features as feature (feature)}
      <li>{feature}</li>
    {/each}
  </ul>

  <h2 id="example">Example</h2>
  <CodeSample code={crate.example} />

  <h2 id="itk">In ITK terms</h2>
  <p>{crate.itk}</p>

  <p><a href={`${REPO}/tree/main/${crate.slug}`}>Source and README</a></p>
</DocPage>
