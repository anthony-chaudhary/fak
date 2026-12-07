# Example output

Captured with:

```bash
./fak serve --mock ... && curl -fsS http://127.0.0.1:18190/v1/router/status
```

Exit status 0. The script builds `fak`, starts `fak serve --mock` on
`127.0.0.1:18190`, reads `/v1/router/status`, and stops the server. The status
JSON has no timestamps, so this output is deterministic on a given tree. The
first run on a cold Go build cache takes several minutes to compile.

```text
[local-router] building fak (cold Go cache can take several minutes)
[local-router] roster:   examples/local-router/accounts.json
[local-router] manifest: examples/local-router/manifest.json
[local-router] serving on 127.0.0.1:18190 (--mock: scripted responses, no model, no keys)
[local-router] GET /v1/router/status
{"schema":"fak-router-status/v1","routing_enabled":true,"default_model":"mock","routes":[{"model":"default","primary":{"account":"local-gpu","kind":"local","upstream_model":"default","locality":"self_hosted","state":"healthy","cooldown_remaining_ms":0,"template_skips":0},"fallbacks":[{"account":"openai","kind":"openai","upstream_model":"gpt-4o-mini","locality":"vendor","state":"healthy","cooldown_remaining_ms":0,"template_skips":0}]},{"model":"frontier","primary":{"account":"anthropic","kind":"anthropic","upstream_model":"claude-sonnet-4-20250514","locality":"vendor","state":"healthy","cooldown_remaining_ms":0,"template_skips":0},"fallbacks":[{"account":"openai","kind":"openai","upstream_model":"gpt-4o","locality":"vendor","state":"healthy","cooldown_remaining_ms":0,"template_skips":0}]},{"model":"private","residency_floor":"local_only","primary":{"account":"local-gpu","kind":"local","upstream_model":"private","locality":"self_hosted","state":"healthy","cooldown_remaining_ms":0,"template_skips":0},"fallbacks":[]}],"totals":{"attempts":0,"successes":0,"failovers":0,"template_skips":0}}
```

How to read it: each route shows its primary account and any fallbacks. The
`private` route has `residency_floor: "local_only"` and no fallbacks, so it
fails closed instead of spilling to cloud. `totals` are all zero because no
request was sent.
