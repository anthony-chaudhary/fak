# Start here: human navigator and task router

*`README.md` is the canonical front door for product overview and quick proof. This page has one job: route you to the right doc for your task without circular loops.*

> **TL;DR:** New here? Start with the 18-page Newcomer Tier below, or jump straight to a task in the router table.

> **Skeptical? Pick your 30-second proof:**
> 1. Offline policy lock: Run `fak preflight --policy examples/customer-support-readonly-policy.json --tool refund_payment --args "{}"` (zero model, key, or GPU).
> 2. Local model in one command: Run `fak up` for an auto-sized local model and OpenAI-compatible endpoint.
> 3. Honest limits & benchmarks: Check [`BENCHMARK-AUTHORITY.md`](BENCHMARK-AUTHORITY.md) and [`CLAIMS.md`](CLAIMS.md) for published losses and per-commit receipts.

The repo holds over 1,200 docs, specs, and notes. To keep things clear, we split them into two tiers: the **Newcomer Tier** (18 core pages) and the **Operator/Maintainer Tier**.

---

## The Newcomer Tier (Essential 18 pages)

If you are new to fak, stick to these 18 core pages. They cover everything needed to understand, install, and run it:

| Document | Purpose |
|---|---|
| [`README.md`](README.md) | Canonical front door, product overview, and 60-second proof. |
| [`GETTING-STARTED.md`](GETTING-STARTED.md) | Concrete setup sequence: offline verification, gateway setup, and local serve. |
| [`docs/fak/tutorial.md`](docs/fak/tutorial.md) | Step-by-step guided first session with captured command outputs. |
| [`docs/repro-packet.md`](docs/repro-packet.md) | Deterministic offline reproducibility packet and policy checks. |
| [`docs/fak/governed-agent-quickstart.md`](docs/fak/governed-agent-quickstart.md) | 10-minute quickstart to launch a governed agent offline. |
| [`docs/fak/server-quickstart.md`](docs/fak/server-quickstart.md) | Stand up a shared OpenAI, Anthropic, or MCP gateway (`fak serve`). |
| [`docs/fak/mac-local-models.md`](docs/fak/mac-local-models.md) | Run local models (Inkling-2-Mini) on Apple Silicon Mac with Metal & interactive chat. |
| [`docs/subagents-guide.md`](docs/subagents-guide.md) | Guide to running parallel subagents with zero cold start via `fak up`. |
| [`docs/integrations/README.md`](docs/integrations/README.md) | Integration chooser for Claude Code, Codex, Cursor, and other harnesses. |
| [`docs/integrations/claude.md`](docs/integrations/claude.md) | Default one-command proxy recipe (`fak guard -- claude`). |
| [`POLICY.md`](POLICY.md) | Schema and reference for authoring default-deny capability floors. |
| [`docs/showcase.html`](docs/showcase.html) | Interactive browser tour of tool call adjudication and caching. |
| [`docs/adoption/troubleshooting-first-run.md`](docs/adoption/troubleshooting-first-run.md) | Symptoms, causes, and one-line fixes for common first-run issues. |
| [`docs/CAPABILITIES.md`](docs/CAPABILITIES.md) | Performance map for token savings, turn elimination, and context reuse. |
| [`docs/architecture.md`](docs/architecture.md) | Architecture boundary and whole-path agent coordination target. |
| [`docs/glossary.md`](docs/glossary.md) | Precise definitions for core runtime terms. |
| [`docs/FAQ.md`](docs/FAQ.md) | Frequently asked questions on setup, protocols, and security. |
| [`CONTRIBUTING.md`](CONTRIBUTING.md) | Guidelines for contributing code or documentation. |

### Quick verification: try it (30 seconds)

Test tool-call adjudication locally without a model or GPU:

```bash
fak preflight --policy examples/customer-support-readonly-policy.json --tool refund_payment --args "{}"
```

**Expected output:**
```
verdict=DENY reason=POLICY_BLOCK by=monitor
```

---

## Task Router: what do you want to do today?

Select the task you need to accomplish to find its primary guide and immediate next action:

| You want to… | Authoritative route | Next action |
|---|---|---|
| Understand what fak is and read the pitch | [`README.md`](README.md) | Read the front door and inspect the hardware benchmark table. |
| Verify the tool-call boundary offline | [`docs/repro-packet.md`](docs/repro-packet.md) | Run the deterministic offline proof with zero downloads (no key, model, or GPU). |
| Install fak on your local machine | [`GETTING-STARTED.md`](GETTING-STARTED.md) | Download a prebuilt binary or run `go install`, then verify your install. |
| Protect an agent you already use | [`docs/integrations/README.md`](docs/integrations/README.md) | Pick your agent harness and launch it behind `fak guard`. |
| Run a shared model gateway | [`docs/fak/server-quickstart.md`](docs/fak/server-quickstart.md) | Launch `fak serve` pointing to an upstream provider or Ollama. |
| Run local models (Inkling-2-Mini) on Apple Silicon Mac | [`docs/fak/mac-local-models.md`](docs/fak/mac-local-models.md) | Run `fak run inkling2-mini` for interactive REPL or `fak up` for the local server. |
| Run concurrent subagents with zero cold start | [`docs/subagents-guide.md`](docs/subagents-guide.md) | Start `fak up` and launch parallel subagents with `fak opencode`, `claude`, or `codex`. |
| Author custom tool allow/deny rules | [`POLICY.md`](POLICY.md) | Dump the built-in policy with `fak policy --dump` and customize it. |
| Fix a command that failed or misbehaved | [`docs/adoption/troubleshooting-first-run.md`](docs/adoption/troubleshooting-first-run.md) | Match your symptom to its cause and apply the one-line fix. |
| Understand how fak coordinates execution | [`docs/architecture.md`](docs/architecture.md) | Review the five-layer observation to typed-effect architecture. |
| Contribute code or documentation | [`CONTRIBUTING.md`](CONTRIBUTING.md) | Check prerequisites, sign the DCO, and follow the contribution workflow. |
| Work on the fak codebase itself (day 1) | [`docs/engineering/first-day.md`](docs/engineering/first-day.md) | Run the 10-minute sanity loop, learn the platform rules, and pick a first task. |

---

## Operator and Maintainer Tier

Use these resources when deploying to production, running fleet infrastructure, or working on the kernel codebase:

### Production and deployment
- Cloud deployment: [`docs/deployment.md`](docs/deployment.md) covers local, fleet, and air-gapped deployment patterns.
- Supported providers: [`docs/supported/clouds.md`](docs/supported/clouds.md) details hosted model provider support.
- Reference architecture: [`docs/vendor/neo-cloud-reference-architecture.md`](docs/vendor/neo-cloud-reference-architecture.md) documents production cloud topologies.
- Rollback procedures: [`docs/ROLLBACK.md`](docs/ROLLBACK.md) details safe recovery steps for bad deployments.
- Security policy: [`SECURITY.md`](SECURITY.md) defines capability security guarantees and private vulnerability disclosure.

### Benchmarks and hardware
- Hardware matrix: [`docs/HARDWARE-MATRIX.md`](docs/HARDWARE-MATRIX.md) lists supported acceleration targets (Apple Silicon, AMD, NVIDIA).
- Benchmark authority: [`BENCHMARK-AUTHORITY.md`](BENCHMARK-AUTHORITY.md) provides canonical benchmarks and claim boundaries.
- Claims register: [`CLAIMS.md`](CLAIMS.md) records shipped, simulated, and stub status for all claims.
- Product status: [`STATUS.md`](STATUS.md) tracks subsystem implementation maturity.

### Kernel internals and repository workflows
- Extending the kernel: [`EXTENDING.md`](EXTENDING.md) explains how to register new leaves without editing core files. New to it? The [kernel-development ladder](docs/explainers/kernel-development/README.md) teaches the same three gates question by question, with a lab and a checkpoint per rung.
- Internal architecture: [`ARCHITECTURE.md`](ARCHITECTURE.md) details kernel subsystem contracts.
- Automated coding agents: [`AGENTS.md`](AGENTS.md) contains operational rules for autonomous workers on the shared trunk.
- Exhaustive documentation index: [`INDEX.md`](INDEX.md) catalogs the full 1,200+ page corpus for name-based lookups and archival research notes.
- Kernel boundary separation: [`docs/fak-vs-dos.md`](docs/fak-vs-dos.md) distinguishes the agent execution path (`fak`) from the work decision path (`dos`).
