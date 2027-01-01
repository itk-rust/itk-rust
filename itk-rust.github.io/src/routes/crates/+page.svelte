<script lang="ts">
  import DocPage from '#lib/components/DocPage.svelte';
  import LinkCards from '#lib/components/LinkCards.svelte';
  import { SECTIONS } from '#lib/data/navigation.js';

</script>

<DocPage lede="Nine crates. Add itk, or only the ones you need.">
<LinkCards links={SECTIONS[2].links} headingLevel={2} />
</DocPage>
