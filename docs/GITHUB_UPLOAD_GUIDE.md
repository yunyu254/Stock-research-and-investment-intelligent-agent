# GitHub Upload Guide

This guide assumes you will upload only the sanitized staging directory:

- `d:\股票涨跌预测智能体\public-staging-stock-agent`

Do not upload the private workspace root.

## Step 1: Create The Repository On GitHub

Use the following settings on the GitHub "New repository" page:

- Repository name:
  - `stock-research-agent-public`
- Description:
  - `Sanitized public snapshot of a stock research system with FastAPI, structured analysis pipelines, evidence extraction, forecasting modules, and memory-aware synthesis.`
- Visibility:
  - `Public`
- `Add README file`:
  - `Off`
- `Add .gitignore`:
  - `No .gitignore`
- `Choose a license`:
  - `No license`

## Step 2: Open A Terminal In The Staging Directory

Use the staging directory only:

```powershell
cd "d:\股票涨跌预测智能体\public-staging-stock-agent"
```

## Step 3: Initialize A Fresh Git Repository

```powershell
git init
git branch -M main
git add .
git commit -m "Initial sanitized public snapshot"
```

## Step 4: Link The Remote Repository

Replace the URL below with your actual GitHub repository URL:

```powershell
git remote add origin https://github.com/<your-account>/stock-research-agent-public.git
```

## Step 5: Push

```powershell
git push -u origin main
```

## Final Check Before Push

- confirm the current path is `public-staging-stock-agent`
- confirm `git status` does not include files outside the staging directory
- confirm no runtime data, logs, databases or private documents were manually copied in
- confirm the repository page is still set to `Public` only if you are satisfied with the sanitized result
