<script lang="ts">
  import DocPage from '#lib/components/DocPage.svelte';
  import CodeSample from '#lib/components/CodeSample.svelte';
  const fake = "itk fake head-ct head.nii.gz --labels truth.nrrd";
  const look = "itk info head.nii.gz --stats\nitk filter slice head.nii.gz slice.nrrd --index 32\nitk filter window slice.nrrd slice.png --center 40 --width 80";
  const process = "itk filter gaussian head.nii.gz smooth.nrrd --sigma 1\nitk filter threshold smooth.nrrd bone.mha --lower 500\nitk segment connected bone.mha parts.nrrd --min-size 100\nitk compare parts.nrrd truth.nrrd";
</script>

<DocPage lede="From a synthetic CT scan to a segmentation you can measure, without any patient data." contents={[{"id":"data","label":"Make some data"},{"id":"look","label":"Look at it"},{"id":"process","label":"Segment the skull"}]}>
<h2 id="data">Make some data</h2>
  <CodeSample language="sh" code={fake} />
  <p>This writes a head CT phantom in Hounsfield units and its ground-truth labels: 1 skull, 2 brain, 3 ventricle, 4 lesion.</p>
  <h2 id="look">Look at it</h2>
  <CodeSample language="sh" code={look} />
  <h2 id="process">Segment the skull</h2>
  <CodeSample language="sh" code={process} />
  <p><code>compare</code> prints Dice and Jaccard for each label. Label 1 in both files is the skull.</p>
</DocPage>
