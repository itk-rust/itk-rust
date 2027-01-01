<script lang="ts">
  import DocPage from '#lib/components/DocPage.svelte';
  import LinkCards from '#lib/components/LinkCards.svelte';
  import { SECTIONS } from '#lib/data/navigation.js';

</script>

<DocPage lede="Install it, run it, and learn the model.">
<LinkCards links={SECTIONS[0].links} headingLevel={2} />
</DocPage>
