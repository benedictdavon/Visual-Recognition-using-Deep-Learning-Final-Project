# Scripts

This folder is reserved for stable, report-friendly command entrypoints.

The original root and `tools/` scripts remain the source-compatible entrypoints
while the refactor proceeds. New wrappers should call into `src/` modules rather
than duplicating logic.
