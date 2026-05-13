"""Original, pre-refactor training modules preserved for reproducibility.

These are the files that actually produced the BoolMin-RLVR results reported
in the blog post. They were forked from a common ancestor in `rna/` during the
campaign, and at the time of publication had drifted from each other (the same
loop, two near-identical files). The shared logic has since been extracted to
`rlvr_core/`; see the repo-root `ARCHITECTURE.md` for the rationale.

Don't import from `legacy/` in new code — use `rlvr_core` instead.
"""
