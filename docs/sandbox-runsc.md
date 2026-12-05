# Sandbox Isolation (`fak sandbox` & gVisor `runsc`)

`fak sandbox` provides tiered command isolation for local and agent-driven execution. Explicit tiers fail closed with `SANDBOX_UNAVAILABLE` whenever the requested runtime is missing or restricted on the host.

## Isolation Tiers

| Tier | Aliases | Runtime | Isolation Boundary |
|---|---|---|---|
| **L0 Wasm** | `l0`, `l0_wasm`, `wasi`, `wazero` | In-process WASI (`wazero`) | Memory-isolated Wasm sandbox, capability-gated, deterministic |
| **L1 Native** | `l1`, `l1_native_os`, `native`, `host` | OS primitives (`bwrap` / namespaces / Seatbelt / Job Objects) | Host OS process and mount isolation |
| **L2 Virtual** | `l2`, `l2_virtual`, `runsc`, `virtual` | gVisor `runsc` (OCI) | User-space kernel interception (`--platform=systrap`, fallback `ptrace`) |

Set `FAK_SANDBOX_TIER` to pin a default tier (`auto`, `l0`, `l1`, `l2`, `wasi`, `runsc`, or `off`).

## CLI Quick Reference

### Probe host capabilities

```bash
fak sandbox probe
fak sandbox probe --json
```

Inspects registered sandbox providers, reports availability and platform details, and prints the recommended tier for this host.

### Check sandbox status

```bash
fak sandbox status
fak sandbox status --json
```

Reports registered providers, availability, recommended tier, and the active `FAK_SANDBOX_TIER` environment value.

### Run a command in a sandbox

```bash
fak sandbox run [flags] -- <cmd> [args...]
```

Common flags:
- `--tier auto|l0|l1|l2|wasi|runsc` — isolation tier (default: `FAK_SANDBOX_TIER` or `auto`; explicit unavailable tiers fail closed with `SANDBOX_UNAVAILABLE`)
- `--workspace <dir>` — workspace directory mounted read-write (default: current directory)
- `--egress blocked|loopback|allowlist|router-only` — outbound network policy (default: `blocked`)
- `--router-endpoint <addr>` — required endpoint when `--egress router-only` is set
- `--allow-host <host>` — repeatable allowed host for `--egress allowlist`
- `--ro <src:dst>` — repeatable read-only bind mount
- `--outbox <dir>` — emit a git bundle (`workspace.bundle`) and metadata (`outbox.json`) on exit
- `--memory-mb <N>` — memory limit in MiB (default: `512`)
- `--timeout <dur>` — execution timeout duration, e.g. `30s` (default: `30s`)
- `--json` — emit structured JSON output

Examples:

```bash
# Run with automatic tier selection and blocked egress
fak sandbox run --workspace . -- uname -a

# Require gVisor runsc (fails closed with SANDBOX_UNAVAILABLE if unavailable)
fak sandbox run --tier runsc --workspace . --egress blocked -- go test ./...

# Mount an extra read-only directory and emit JSON
fak sandbox run --tier l1 --ro /opt/testdata:/testdata --json -- ls /testdata
```

## Installing `runsc` (Linux / WSL2)

Install the official gVisor `runsc` binary with SHA-512 verification:

```bash
ARCH=$(uname -m)
URL="https://storage.googleapis.com/gvisor/releases/release/latest/${ARCH}"

curl -fsSLO "${URL}/runsc"
curl -fsSLO "${URL}/runsc.sha512"
sha512sum -c runsc.sha512

chmod 0755 runsc
sudo install -m 0755 runsc /usr/local/bin/runsc
rm -f runsc runsc.sha512
runsc --version
```

### WSL2 / Ubuntu AppArmor User Namespace Note

On Ubuntu 24.04+ and some WSL2 kernels, `kernel.apparmor_restrict_unprivileged_userns=1` blocks unprivileged user namespaces. `fak` detects this condition and fails closed with `SANDBOX_UNAVAILABLE (userns-restricted)` rather than silently degrading.

To verify your host setting:

```bash
cat /proc/sys/kernel/apparmor_restrict_unprivileged_userns
```

If set to `1`, either configure an AppArmor profile permitting `runsc` userns or allow unprivileged user namespaces according to your host security policy, then re-run `fak sandbox probe`.

## Installing `bwrap` (Linux / WSL2)

For L1 native OS isolation on Linux and WSL2, install `bubblewrap` from your signed distribution repository:

### Debian / Ubuntu

```bash
sudo apt-get update
sudo apt-get install -y bubblewrap
bwrap --version
```

### Fedora / RHEL

```bash
sudo dnf install -y bubblewrap
bwrap --version
```

### Verify with `fak`

```bash
fak sandbox probe --json
```
