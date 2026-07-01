# Public Boundary Plan

## Goal

Expose the engineering structure of the stock research system without exposing any runtime, credential, deployment or organization-specific details.

## Public Scope

- FastAPI application entry, routers, response schemas and service layer
- Ingestion, extraction, feature and forecast modules as code examples
- SQLAlchemy table models and session setup
- Sample stock pool and research profile files with illustrative values only
- Public-safe configuration example
- Repository-level README and release checklist

## Out-of-Scope

- Production or trial credentials of any kind
- Private news vendors, workflow keys and model gateway endpoints
- Remote search bridges, SSH tunnels, jump hosts and deployment scripts
- Live runtime databases, task logs, caches, artifacts and exported datasets
- Internal runbooks, handoff notes and organization-specific instructions
- Proprietary SDK installers or third-party binaries

## Release Strategy

1. Build a separate staging copy instead of modifying the running workspace.
2. Copy only whitelisted code and configuration skeletons.
3. Replace private or domain-misaligned UI text with a neutral project overview.
4. Recreate only the minimum public docs needed to explain scope and safety.
5. Rescan the staging tree for credentials, server details, jump-host hints and private identifiers.

## Safety Rules Applied

- Security takes priority over completeness.
- Public files must be self-contained and readable without internal context.
- Any feature that depends on private infrastructure stays as an empty placeholder or is excluded entirely.
- Removing the staging directory must not affect the original system.
