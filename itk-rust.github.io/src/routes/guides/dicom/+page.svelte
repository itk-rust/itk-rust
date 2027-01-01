<script lang="ts">
  import DocPage from '#lib/components/DocPage.svelte';
  import CodeSample from '#lib/components/CodeSample.svelte';
  import Callout from '#lib/components/Callout.svelte';
  const convert = "itk convert path/to/series volume.nii.gz\nitk info volume.nii.gz";
  const fake = "itk fake chest-ct series --dicom --size 128,128,40\nitk convert series chest.nrrd";
</script>

<DocPage lede="Turn a directory of slices into one volume with correct geometry." contents={[{"id":"convert","label":"Convert"},{"id":"try","label":"Try it with synthetic data"}]}>
<h2 id="convert">Convert</h2>
  <CodeSample language="sh" code={convert} />
  <p>Slices are ordered by their position, not their file names. Rescale slope and intercept are applied. If a slice is missing you get an error rather than a distorted volume. If the directory holds several series, the error lists them.</p>
  <Callout type="warning" heading="This is not de-identification">
    <p>Converting drops DICOM attributes, but pixels may contain burned-in text, and a face can be reconstructed from a head scan.</p>
  </Callout>
  <h2 id="try">Try it with synthetic data</h2>
  <CodeSample language="sh" code={fake} />
</DocPage>
