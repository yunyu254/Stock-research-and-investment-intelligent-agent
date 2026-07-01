# Upload Checklist

## Staging Independence

- [x] Public snapshot lives in `public-staging-stock-agent/`
- [x] Running workspace remains untouched outside the staging directory
- [x] Deleting the staging directory does not remove production code or data

## Sensitive Data Removal

- [x] No real API keys or workflow secrets
- [x] No server IPs, jump hosts, SSH users or passwords
- [x] No runtime databases, caches, artifacts or exported datasets
- [x] No deployment scripts or remote bridge instructions
- [x] No lab, school, mentor or organization identifiers

## Public Docs

- [x] `README.md` describes purpose, structure, run steps and public limits
- [x] `docs/PUBLIC_SENSITIVE_INVENTORY.md` lists excluded risk classes
- [x] `docs/PUBLIC_BOUNDARY_PLAN.md` defines the release boundary
- [x] `docs/PUBLIC_FILE_PLAN.md` records keep/rewrite/exclude decisions

## Final Review Required Before GitHub Push

- [ ] Re-run keyword scan after the last manual edits
- [ ] Spot-check the UI text and README for accidental private wording
- [ ] Confirm no newly added sample file contains real identifiers
- [ ] Initialize a fresh Git repository from the staging directory, not from the private workspace root
