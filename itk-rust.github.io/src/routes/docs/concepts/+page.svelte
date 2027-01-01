<script lang="ts">
  import DocPage from '#lib/components/DocPage.svelte';
  import CodeSample from '#lib/components/CodeSample.svelte';
  import Callout from '#lib/components/Callout.svelte';
  const formula = "point = origin + direction * (spacing * index)";
</script>

<DocPage lede="The same model as ITK: pixels on a grid, placed in physical space." contents={[{"id":"image","label":"Images"},{"id":"space","label":"Physical space"},{"id":"transforms","label":"Transforms"}]}>
<h2 id="image">Images</h2>
  <p>An image is a grid of 1 to 4 axes with one number per pixel. Index 0 varies fastest.</p>
  <h2 id="space">Physical space</h2>
  <p>Each image has a spacing, an origin (the centre of the first pixel), and a direction matrix:</p>
  <CodeSample language="text" code={formula} />
  <p>Units are millimetres and the axes are <strong>LPS</strong>: x toward the patient's left, y toward the back, z toward the head. NIfTI files store RAS; they are converted as they are read and written.</p>
  <Callout heading="Same grid">
    <p>Pixelwise operations require two images to occupy the same physical grid, not merely to have the same size. Resample one first if they differ.</p>
  </Callout>
  <h2 id="transforms">Transforms</h2>
  <p>A resampling or registration transform maps a point of the output (fixed) image to a point of the input (moving) image, as in ITK.</p>
</DocPage>
