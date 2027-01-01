<script lang="ts">
  import DocPage from '#lib/components/DocPage.svelte';
  import CodeSample from '#lib/components/CodeSample.svelte';
  const register = "itk register fixed.nrrd moving.nrrd --kind rigid --center-init \\\n    -o aligned.nrrd --transform-out motion.tfm";
  const apply = "itk apply --reference fixed.nrrd --transform motion.tfm moving-labels.nrrd aligned-labels.nrrd --nearest";
</script>

<DocPage lede="Find the motion between two images, save it, and resample." contents={[{"id":"register","label":"Register"},{"id":"transform","label":"Reuse the transform"}]}>
<h2 id="register">Register</h2>
  <CodeSample language="sh" code={register} />
  <p>Use <code>--metric mean-squares</code> when both images share an intensity scale, as two CT scans do, and <code>correlation</code> when intensities differ by a linear change. There is no mutual information metric, so CT to MR registration is out of scope.</p>
  <h2 id="transform">Reuse the transform</h2>
  <CodeSample language="sh" code={apply} />
  <p>The .tfm file is ITK's text format, so ITK and tools built on it can read it.</p>
</DocPage>
