<script lang="ts">
  import DocPage from '#lib/components/DocPage.svelte';
  import LinkCards from '#lib/components/LinkCards.svelte';
  import { SECTIONS } from '#lib/data/navigation.js';

</script>

<DocPage lede="One task per page, with commands you can copy.">
<LinkCards links={SECTIONS[1].links} headingLevel={2} />
</DocPage>
