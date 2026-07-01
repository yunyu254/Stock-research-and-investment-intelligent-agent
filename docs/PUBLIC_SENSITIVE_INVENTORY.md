# Sensitive Inventory

This file records the sensitive asset classes found in the private workspace and how the public snapshot treats them.

## Excluded Asset Classes

- Environment files with real credentials or host configuration:
  - `.env`
  - `.env.kb_remote.example`
- Runtime state and generated data:
  - `runtime/`
  - `data/`
  - `logs/`
  - `*.db`
  - `*.log`
- Local environments and vendored binaries:
  - `venv/`
  - `.venv_choice/`
  - `EMQuantAPI_Python/`
- Local launch and deployment entrypoints:
  - `一键启动智能体.bat`
  - `启动本地API.bat`
  - `启动知识检索隧道.bat`
  - `启动知识检索并体检.bat`
  - `首次使用向导.bat`
- Internal or high-risk documentation:
  - tunnel and remote bootstrap runbooks
  - lab or internal setup notes
  - deployment and bridge instructions
- Legacy or private integration paths:
  - `src/`
  - SSH or tunnel utilities
  - remote bridge scripts

## Sensitive Patterns Reviewed

- API keys, tokens, bearer strings and shared secrets
- Real server addresses, jump hosts, SSH users, passwords and remote paths
- Dify workflow keys and private model gateway URLs
- Debug traces, probe outputs and runtime diagnostics
- Lab, school, mentor and organization identifiers
- Private datasets, PDFs, notebook stores, caches and artifacts

## Public-Safe Replacements

- `.env.example` rewritten with blank placeholders and relative paths
- `shared/config/settings.py` rewritten to derive paths locally instead of using private absolute paths
- `shared/stock_pool/` replaced with a tiny illustrative sample
- `frontend-react/src/App.jsx` replaced with a static architecture overview page
