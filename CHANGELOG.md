# Changelog

## v1.0.1 (2026-12-13)

Based on manuscript commit `a2ab373accb342502abba47a43f65bca7e6b1777`.

- Keep nonbonded geometry loss active when bond and angle losses are disabled.
- Stop refinement with an explicit error when geometry-restraint initialization
  fails, rather than silently substituting zero bond, angle, and nonbonded losses.
- Add regression tests for independent nonbonded activation and geometry
  initialization failure handling.
