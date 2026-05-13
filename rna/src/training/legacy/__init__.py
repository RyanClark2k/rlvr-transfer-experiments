"""Original, pre-refactor training modules preserved for reproducibility.

These are the files that actually produced the RNAmin-RLVR results reported
in the blog post. They were forked from `circuits/src/training/` during the
campaign so RNA could land lessons (KL await, _strip_mask, checkpoint
verification) without destabilising the running BoolMin training. The shared
logic has since been extracted to `rlvr_core/`; see the repo-root
`ARCHITECTURE.md` for the rationale.

Don't import from `legacy/` in new code — use `rlvr_core` instead.
"""
