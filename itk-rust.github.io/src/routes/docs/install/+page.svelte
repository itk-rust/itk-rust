<script lang="ts">
  import DocPage from '#lib/components/DocPage.svelte';
  import CodeSample from '#lib/components/CodeSample.svelte';
  import Callout from '#lib/components/Callout.svelte';
  const cargo = "cargo install itk";
  const brew = "brew install itk-rust/tap/itk";
  const apt = "sudo apt install itk";
  const winget = "winget install itk-rust.itk";
  const choco = "choco install itk";
  const scoop = "scoop bucket add itk-rust https://github.com/itk-rust/scoop-bucket\nscoop install itk-rust/itk";
  const repository = "sudo install -d -m 0755 /etc/apt/keyrings\ncurl -fsSL https://itk-rust.github.io/apt/itk.asc | sudo tee /etc/apt/keyrings/itk.asc >/dev/null\nsudo tee /etc/apt/sources.list.d/itk.sources >/dev/null <<'SOURCES'\nTypes: deb\nURIs: https://itk-rust.github.io/apt\nSuites: ./\nSigned-By: /etc/apt/keyrings/itk.asc\nSOURCES\nsudo apt update\nsudo apt install itk";
  const library = "cargo add itk --no-default-features --features io,filter";
  const source = "git clone https://github.com/itk-rust/itk-rust.git\ncd itk-rust\ncargo test\ncargo install --path itk --locked";
</script>

<DocPage lede="One command, named itk, and libraries you add with Cargo." contents={[{"id":"command","label":"The command"},{"id":"names","label":"About the name itk"},{"id":"apt","label":"Add the APT repository"},{"id":"library","label":"As a library"},{"id":"source","label":"From source"}]}>
<Callout heading="Available today">
    <p>Cargo, and the downloads on the <a href="https://github.com/itk-rust/itk-rust/releases/tag/v0.1.0">0.1.0 release</a>. The Chocolatey and Winget packages are waiting for their reviewers. Homebrew, Scoop, and APT are not available yet.</p>
  </Callout>

  <h2 id="command">The command</h2>
  <CodeSample language="sh" caption="Any platform with Rust 1.99 or later" code={cargo} />
  <CodeSample language="sh" caption="macOS and Linux with Homebrew" code={brew} />
  <CodeSample language="sh" caption="Debian and Ubuntu, after adding the repository below" code={apt} />
  <CodeSample language="powershell" caption="Windows with Chocolatey" code={choco} />
  <CodeSample language="powershell" caption="Windows with Winget" code={winget} />
  <CodeSample language="powershell" caption="Windows with Scoop" code={scoop} />

  <h2 id="names">About the name itk</h2>
  <p>Homebrew's own repository already has a formula named <code>itk</code>: the C++ Insight Toolkit. A plain <code>brew install itk</code> installs that, not this project, so use the full name above once the tap exists. The two cannot be installed by Homebrew at the same time.</p>
  <p>Debian and Ubuntu do not ship this project. Once its signed repository is online, <code>apt install itk</code> will work after you add it.</p>

  <h2 id="apt">Add the APT repository</h2>
  <CodeSample language="sh" code={repository} />

  <h2 id="library">As a library</h2>
  <CodeSample language="sh" code={library} />
  <p>The <code>cli</code> feature is on by default so that <code>cargo install itk</code> works. Libraries should turn default features off and choose from <code>io</code>, <code>dicom</code>, <code>filter</code>, <code>segmentation</code>, <code>registration</code>, <code>fake</code>, or <code>full</code>.</p>

  <h2 id="source">From source</h2>
  <CodeSample language="sh" code={source} />
  <p>No C or C++ compiler, CMake, or ITK installation is needed.</p>
</DocPage>
