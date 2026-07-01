# File-Level Plan

## Kept

- `apps/api/app/`
- `services/`
- `shared/config/`
- `shared/db/`
- `shared/stock_pool/` with public sample content only
- `frontend-react/` with static overview UI
- `requirements.txt`
- `.gitignore`
- `.env.example`
- `README.md`
- `docs/PUBLIC_*.md`

## Rewritten

- `shared/config/settings.py`
  - private absolute paths replaced with local-relative defaults
  - demo user id made generic
- `.env.example`
  - remote bridge and jump-host fields removed
  - host and path values converted to safe placeholders
- `frontend-react/src/App.jsx`
  - private or misaligned product text removed
  - runtime calls removed
  - static architecture overview added
- `shared/stock_pool/core_pool.yaml`
  - small illustrative sample added
- `shared/stock_pool/research_profiles.yaml`
  - small illustrative sample added

## Excluded

- `.env`
- `.env.kb_remote.example`
- `runtime/`
- `data/`
- `logs/`
- `venv/`
- `.venv_choice/`
- `EMQuantAPI_Python/`
- `src/`
- all `.bat`, `.ps1`, `.sh` operational launchers
- internal and remote-setup runbooks from the original `docs/`

## Rationale

- The kept files are enough to demonstrate architecture, typed interfaces and pipeline design.
- The rewritten files remove environment-specific assumptions and domain carry-over from earlier local prototypes.
- The excluded files either contain secrets, reveal infrastructure, carry private data or are unnecessary for a public technical snapshot.
