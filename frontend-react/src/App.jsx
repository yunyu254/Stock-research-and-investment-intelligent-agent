import React from 'react';
import { Activity, Brain, Database, Layers3, Newspaper, Shield, Workflow } from 'lucide-react';

const sections = [
  {
    title: 'Backend API',
    icon: Activity,
    items: [
      'FastAPI routers for analysis, market, documents, evidence, features, predictions and task pipelines.',
      'Structured decision-pack output for single-stock and market-level research summaries.',
      'Health and readiness endpoints for local orchestration and workflow integration.',
    ],
  },
  {
    title: 'Research Outputs',
    icon: Brain,
    items: [
      'Decision-pack synthesis separates raw signals from final report-ready judgments.',
      'Market-overview outputs expose stance, priority lists, freshness and observability fields.',
      'The design favors structured JSON payloads that can be consumed by downstream tools.',
    ],
  },
  {
    title: 'Research Pipeline',
    icon: Workflow,
    items: [
      'News ingestion, evidence extraction, feature building and forecast evaluation are organized as task services.',
      'Analysis service merges structured market data, documents, evidences and memory artifacts into report-ready payloads.',
      'The public snapshot keeps the code paths and removes private runtime assets, logs and deployment bridges.',
    ],
  },
  {
    title: 'Data Layer',
    icon: Database,
    items: [
      'SQLAlchemy models cover securities, raw documents, evidence items, features, predictions and task logs.',
      'Settings support SQLite by default and optional PostgreSQL or Redis for richer local deployments.',
      'All public defaults use local relative paths and empty placeholders instead of real environments.',
    ],
  },
  {
    title: 'Knowledge + Memory',
    icon: Layers3,
    items: [
      'Research context layers organize company-direct, sector-theme, supply-chain and macro-style evidence.',
      'Analysis memory and market memory modules compare the latest run with recent historical records.',
      'Remote search interfaces stay in code, but remote endpoints, tunnels and internal documents are excluded.',
    ],
  },
  {
    title: 'Vendor Integration',
    icon: Newspaper,
    items: [
      'The ingestion layer keeps adapters for free news sources and optional vendor SDK entry points.',
      'Public configuration examples keep Dify, Choice and vector settings as blank placeholders.',
      'Vendor credentials, workflow keys and private SDK binaries are intentionally absent.',
    ],
  },
  {
    title: 'Safety Boundary',
    icon: Shield,
    items: [
      'No runtime databases, caches, artifacts, logs, deployment scripts or debug traces are shipped.',
      'No lab, school, mentor, server, SSH, jump-host or remote-bridge details are present.',
      'This UI is a static overview page for repository visitors, not a production control panel.',
    ],
  },
];

function App() {
  return (
    <div className="min-h-screen bg-slate-950 text-slate-100">
      <main className="mx-auto flex max-w-6xl flex-col gap-10 px-6 py-10">
        <section className="rounded-3xl border border-slate-800 bg-slate-900/80 p-8 shadow-2xl shadow-slate-950/30">
          <div className="flex items-center gap-3 text-sm uppercase tracking-[0.25em] text-slate-400">
            <Brain className="h-4 w-4" />
            Public Engineering Snapshot
          </div>
          <h1 className="mt-4 text-4xl font-semibold tracking-tight text-white">
            Stock Research Agent
          </h1>
          <p className="mt-4 max-w-3xl text-base leading-7 text-slate-300">
            This public page summarizes the modules kept in the GitHub-safe snapshot. The
            repository focuses on architecture, typed interfaces and data pipeline structure
            instead of private credentials, internal deployment assets or live runtime data.
          </p>
          <div className="mt-6 grid gap-4 text-sm text-slate-300 md:grid-cols-3">
            <div className="rounded-2xl border border-slate-800 bg-slate-950/60 p-4">
              <div className="font-medium text-white">Primary Stack</div>
              <div className="mt-2">Python, FastAPI, SQLAlchemy, React, Vite</div>
            </div>
            <div className="rounded-2xl border border-slate-800 bg-slate-950/60 p-4">
              <div className="font-medium text-white">Research Focus</div>
              <div className="mt-2">Single-stock analysis, market overview, news-evidence pipelines</div>
            </div>
            <div className="rounded-2xl border border-slate-800 bg-slate-950/60 p-4">
              <div className="font-medium text-white">Public Boundary</div>
              <div className="mt-2">Code only, no secrets, no runtime state, no internal routing details</div>
            </div>
          </div>
        </section>

        <section className="grid gap-4 md:grid-cols-4">
          <div className="rounded-3xl border border-slate-800 bg-slate-900/80 p-5">
            <div className="text-xs uppercase tracking-[0.2em] text-slate-400">Typed Contracts</div>
            <div className="mt-3 text-sm leading-6 text-slate-300">
              Pydantic response schemas and SQLAlchemy entities keep API outputs explicit and inspectable.
            </div>
          </div>
          <div className="rounded-3xl border border-slate-800 bg-slate-900/80 p-5">
            <div className="text-xs uppercase tracking-[0.2em] text-slate-400">Pipeline Design</div>
            <div className="mt-3 text-sm leading-6 text-slate-300">
              Ingestion, extraction, feature generation and forecasting remain decoupled but composable.
            </div>
          </div>
          <div className="rounded-3xl border border-slate-800 bg-slate-900/80 p-5">
            <div className="text-xs uppercase tracking-[0.2em] text-slate-400">Memory Layer</div>
            <div className="mt-3 text-sm leading-6 text-slate-300">
              Analysis memory and market memory make recent conclusions comparable instead of isolated.
            </div>
          </div>
          <div className="rounded-3xl border border-slate-800 bg-slate-900/80 p-5">
            <div className="text-xs uppercase tracking-[0.2em] text-slate-400">Operational Safety</div>
            <div className="mt-3 text-sm leading-6 text-slate-300">
              Public defaults strip credentials, runtime assets and deployment details while preserving code structure.
            </div>
          </div>
        </section>

        <section className="grid gap-5 md:grid-cols-2 xl:grid-cols-3">
          {sections.map((section) => {
            const Icon = section.icon;
            return (
              <article
                key={section.title}
                className="rounded-3xl border border-slate-800 bg-slate-900/80 p-6 shadow-lg shadow-slate-950/20"
              >
                <div className="flex items-center gap-3">
                  <div className="rounded-2xl bg-slate-800 p-3 text-sky-300">
                    <Icon className="h-5 w-5" />
                  </div>
                  <h2 className="text-lg font-semibold text-white">{section.title}</h2>
                </div>
                <ul className="mt-5 space-y-3 text-sm leading-6 text-slate-300">
                  {section.items.map((item) => (
                    <li key={item} className="rounded-2xl bg-slate-950/50 px-4 py-3">
                      {item}
                    </li>
                  ))}
                </ul>
              </article>
            );
          })}
        </section>

        <section className="rounded-3xl border border-slate-800 bg-slate-900/80 p-8">
          <h2 className="text-2xl font-semibold text-white">What This Snapshot Excludes</h2>
          <div className="mt-5 grid gap-4 text-sm leading-6 text-slate-300 md:grid-cols-2">
            <div className="rounded-2xl bg-slate-950/50 p-4">
              Real API keys, workflow secrets, private model gateways, vendor accounts and SDK binaries
            </div>
            <div className="rounded-2xl bg-slate-950/50 p-4">
              Runtime databases, caches, artifacts, exported datasets, logs and debug session traces
            </div>
            <div className="rounded-2xl bg-slate-950/50 p-4">
              Remote SSH or jump-host scripts, bridge endpoints, deployment paths and internal runbooks
            </div>
            <div className="rounded-2xl bg-slate-950/50 p-4">
              Lab, school, mentor, organization identifiers and collaborator-specific handoff material
            </div>
          </div>
        </section>
      </main>
    </div>
  );
}

export default App;
