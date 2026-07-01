# Public Release Decision

## Current Decision

The staging snapshot can be prepared for GitHub upload after one final keyword rescan and a manual README/UI wording pass.

## Why It Is Close To Ready

- The snapshot is isolated inside `public-staging-stock-agent/`.
- High-risk directories and runtime assets are excluded.
- Public configuration files no longer contain private absolute paths, jump hosts or bridge settings.
- The UI no longer exposes private names, sector-specific legacy wording or runtime endpoints.
- Public docs explain scope and exclusions without relying on internal handoff context.

## Remaining Gate

- Run one more repository-wide sensitive keyword scan on the staging tree after all edits are finished.
- If that scan only returns expected placeholder terms and public-safe localhost defaults, the snapshot is ready to upload.
