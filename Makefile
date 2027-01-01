# ITK for Rust. Building and testing is cargo's job; this holds the rest.

WEBSITE_PREFIX := itk-rust.github.io
WEBSITE_REMOTE := website
WEBSITE_URL := https://github.com/itk-rust/itk-rust.github.io.git

.PHONY: help check publish website-remote

help:
	@echo 'make check     Run the checks listed in AGENTS.md'
	@echo 'make publish   Push $(WEBSITE_PREFIX)/ to $(WEBSITE_URL), forced'

check:
	cargo fmt --all --check
	cargo clippy --all-targets --all-features -- -D warnings
	cargo test
	RUSTDOCFLAGS='-D warnings' cargo doc --no-deps --all-features
	cargo deny --all-features check

website-remote:
	@git remote get-url $(WEBSITE_REMOTE) >/dev/null 2>&1 \
	  || git remote add $(WEBSITE_REMOTE) $(WEBSITE_URL)

# GitHub builds an organization site only from its own repository, so this
# splits the site directory out of the workspace history and pushes it there.
# The push is forced: do not commit directly in the website repository.
publish: website-remote
	git push --force $(WEBSITE_REMOTE) "$$(git subtree split --prefix=$(WEBSITE_PREFIX) HEAD):refs/heads/main"
