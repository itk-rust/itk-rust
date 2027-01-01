<script lang="ts">
  import DocPage from '#lib/components/DocPage.svelte';

</script>

<DocPage lede="This project exists because of the Insight Toolkit." contents={[{"id":"itk","label":"The Insight Toolkit"},{"id":"cite","label":"Cite ITK"},{"id":"license","label":"License"},{"id":"affiliation","label":"No affiliation"},{"id":"others","label":"Also built on"}]}>
<h2 id="itk">The Insight Toolkit</h2>
  <p><a href="https://itk.org">ITK</a> is the open-source toolkit for N-dimensional image processing, segmentation, and registration. The U.S. National Library of Medicine created it in 1999, and Kitware, universities, and many contributors have built it since. Its copyright is held by NumFOCUS and the Insight Software Consortium.</p>
  <p>ITK for Rust follows ITK's concepts, many of its names, its LPS convention, and its MetaImage and transform formats. The Rust code was written for this project; it is not a translation of ITK's source. It covers a small part of what ITK does. For serious breadth, use <a href="https://github.com/InsightSoftwareConsortium/ITK">ITK itself</a>.</p>
  <h2 id="cite">Cite ITK</h2>
  <ul>
    <li>McCormick M, Liu X, Jomier J, Marion C, Ibanez L. ITK: enabling reproducible research and open science. <em>Front Neuroinform.</em> 2014;8:13. <a href="https://doi.org/10.3389/fninf.2014.00013">doi:10.3389/fninf.2014.00013</a></li>
    <li>Yoo TS, Ackerman MJ, Lorensen WE, Schroeder W, Chalana V, Aylward S, Metaxas D, Whitaker R. Engineering and Algorithm Design for an Image Processing API: A Technical Report on ITK. <em>Medicine Meets Virtual Reality</em>, IOS Press, 2002, 586-592.</li>
  </ul>
  <h2 id="license">License</h2>
  <p>Apache License 2.0, the same license as ITK.</p>
  <h2 id="affiliation">No affiliation</h2>
  <p>This is an independent project, not affiliated with, sponsored by, or endorsed by NumFOCUS, the Insight Software Consortium, Kitware, or the ITK developers.</p>
  <h2 id="others">Also built on</h2>
  <p>DICOM reading uses <a href="https://github.com/Enet4/dicom-rs">dicom-rs</a>. This site uses the <a href="https://github.com/LilyDesignSystem">Lily Design System</a>.</p>
</DocPage>
