<script lang="ts">
  import DocPage from '#lib/components/DocPage.svelte';

</script>

<DocPage lede="Geometry always arrives in LPS millimetres. Anything that cannot be read exactly is an error." contents={[{"id":"table","label":"Support"},{"id":"refused","label":"Refused on purpose"},{"id":"checked","label":"Checked against ITK"}]}>
<h2 id="table">Support</h2>
  <div class="table-wrap">
    <table>
      <thead><tr><th scope="col">Format</th><th scope="col">Extensions</th><th scope="col">Read</th><th scope="col">Write</th></tr></thead>
      <tbody>
        <tr><td>NIfTI-1</td><td>.nii, .nii.gz</td><td>yes</td><td>yes</td></tr>
        <tr><td>NRRD</td><td>.nrrd, .nhdr</td><td>yes</td><td>.nrrd</td></tr>
        <tr><td>MetaImage</td><td>.mha, .mhd</td><td>yes</td><td>yes</td></tr>
        <tr><td>PNG, 2D grayscale</td><td>.png</td><td>yes</td><td>8 and 16 bit</td></tr>
        <tr><td>DICOM</td><td>.dcm, directory</td><td>uncompressed</td><td>synthetic data only</td></tr>
        <tr><td>ITK transform</td><td>.tfm</td><td>affine, translation</td><td>affine</td></tr>
      </tbody>
    </table>
  </div>
  <h2 id="refused">Refused on purpose</h2>
  <ul>
    <li>Colour or vector pixels, compressed or enhanced multi-frame DICOM, NIfTI .hdr/.img pairs and NIfTI-2.</li>
    <li>DICOM series with missing, duplicated, unevenly spaced, or gantry-tilted slices.</li>
    <li>Headers that name a data file outside their own directory.</li>
  </ul>
  <h2 id="checked">Checked against ITK</h2>
  <p>NIfTI, NRRD, MetaImage, a DICOM series, and transform files were exchanged in both directions with ITK 5.4.8, comparing geometry and pixels. That was a one-off check on macOS with synthetic data, not a certification.</p>
</DocPage>
