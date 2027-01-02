<script lang="ts">
  import DocPage from '#lib/components/DocPage.svelte';

</script>

<DocPage lede="Geometry always arrives in LPS millimetres. Anything that cannot be read exactly is an error." contents={[{"id":"table","label":"Support"},{"id":"refused","label":"Refused on purpose"},{"id":"checked","label":"Checked against ITK"}]}>
<h2 id="table">Support</h2>
  <div class="table-wrap">
    <table>
      <thead><tr><th scope="col">Format</th><th scope="col">Extensions</th><th scope="col">Read</th><th scope="col">Write</th></tr></thead>
      <tbody>
        <tr><td>NIfTI-1</td><td>.nii, .nii.gz, .hdr/.img</td><td>yes</td><td>yes</td></tr>
        <tr><td>NRRD</td><td>.nrrd, .nhdr</td><td>yes</td><td>yes</td></tr>
        <tr><td>MetaImage</td><td>.mha, .mhd</td><td>yes</td><td>yes</td></tr>
        <tr><td>PNG, 2D grayscale</td><td>.png</td><td>yes</td><td>8 and 16 bit</td></tr>
        <tr><td>VTK legacy structured points</td><td>.vtk</td><td>yes</td><td>binary</td></tr>
        <tr><td>MRC</td><td>.mrc, .rec</td><td>yes</td><td>yes</td></tr>
        <tr><td>GIPL</td><td>.gipl</td><td>yes</td><td>yes</td></tr>
        <tr><td>BMP, 2D grayscale</td><td>.bmp</td><td>yes</td><td>yes</td></tr>
        <tr><td>Bio-Rad</td><td>.pic</td><td>yes</td><td>yes</td></tr>
        <tr><td>Stimulate</td><td>.spr</td><td>yes</td><td>yes</td></tr>
        <tr><td>DICOM</td><td>.dcm, directory</td><td>uncompressed</td><td>synthetic data only</td></tr>
        <tr><td>ITK transforms</td><td>.tfm, .txt, .mat</td><td>yes</td><td>yes (library)</td></tr>
      </tbody>
    </table>
  </div>
  <h2 id="refused">Refused on purpose</h2>
  <ul>
    <li>Colour or vector pixels, compressed or enhanced multi-frame DICOM, Analyze 7.5, and NIfTI-2.</li>
    <li>Writing a rotated image to a format that cannot record its direction.</li>
    <li>DICOM series with missing, duplicated, unevenly spaced, or gantry-tilted slices.</li>
    <li>Headers that name a data file outside their own directory.</li>
  </ul>
  <h2 id="checked">Checked against ITK</h2>
  <p>These formats were exchanged in both directions with ITK 5.4.8, comparing geometry and pixels, on synthetic data. This is not a certification.</p>
</DocPage>
