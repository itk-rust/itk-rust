<script lang="ts">
  import DocPage from '#lib/components/DocPage.svelte';
  import CodeSample from '#lib/components/CodeSample.svelte';
  const commands = "itk fake chest-ct chest.nrrd --labels truth.nrrd\nitk segment grow chest.nrrd right.nrrd --seed 37,60,32 --lower -900 --upper -700\nitk segment morphology close right.nrrd clean.nrrd --radius 1\nitk compare clean.nrrd truth.nrrd";
  const rust = "use itk::{fake, segmentation};\n\nlet phantom = fake::chest_ct([128, 128, 64], 3.0, 1)?;\nlet lung = segmentation::connected_threshold(\n    &phantom.image,\n    &[vec![37, 60, 32]],\n    -900.0,\n    -700.0,\n    Default::default(),\n)?;\nlet overlap = segmentation::label_overlap(&lung, &phantom.labels)?;\nprintln!(\"Dice {:.3}\", overlap[&1].dice());";
</script>

<DocPage lede="Threshold, clean up, keep the largest objects, and compare with a reference." contents={[{"id":"lungs","label":"Lungs in a chest CT phantom"},{"id":"rust","label":"In Rust"}]}>
<h2 id="lungs">Lungs in a chest CT phantom</h2>
  <CodeSample language="sh" code={commands} />
  <p>Air outside the body touches the image border, so it is one large object. <code>segment grow</code> from a seed inside a lung avoids it.</p>
  <h2 id="rust">In Rust</h2>
  <CodeSample code={rust} />
</DocPage>
