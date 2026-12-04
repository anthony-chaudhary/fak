# Local harness web UI demo captured output

Command, run from the repository root:

```console
go run ./cmd/harnesswebdemo --selfcheck
```

The block below is the complete deterministic stdout capture consumed by the package regression test.

<!-- BEGIN SELFCHECK OUTPUT -->
```text
HARNESS_WEB_SELFCHECK ok protocol=fak.harness.run/v1 normal=8 resumed=2 approval=4 failure=3 skins=2 runs=3 goals=1 dashboards=8 personalities=1 html_sha256=5d76e4aa8c15e04a2a55c7ea8213579b9758f2fa192fd83cc575c890e42e4782
```
<!-- END SELFCHECK OUTPUT -->
