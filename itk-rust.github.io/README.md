# itk-rust.github.io

Source of <https://itk-rust.github.io/>, the site of
[ITK for Rust](https://github.com/itk-rust/itk-rust): an independent project
inspired by the [Insight Toolkit (ITK)](https://itk.org).

Built with SvelteKit 3 (static adapter) and the
[Lily Design System](https://github.com/LilyDesignSystem) headless Svelte
components with its light and dark themes.

Edit in `itk-rust.github.io/` of the workspace, then run `make publish` there.
This repository is an export; `deploy.yml` builds it and publishes to Pages.

```sh
pnpm install
pnpm dev
pnpm check && pnpm build
```

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
