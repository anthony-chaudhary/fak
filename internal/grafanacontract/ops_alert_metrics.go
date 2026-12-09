package grafanacontract

import (
	"regexp"
	"sort"
	"strings"
)

func PrivateOpsExporterPaths() []string {
	return []string{
		"platform/ops/dashboard/dashboard.go",
		"platform/ops/dashboard/render_prometheus.go",
		"cmd/fak-sync/ops_throughput_metrics.go",
		"cmd/fak-sync/sync_b_ops_throughput_render.go",
	}
}

var fakOpsMetricName = regexp.MustCompile(`\bfak_ops_[a-z0-9_]+`)

func ExtractFakOpsMetricNames(expr string) []string {
	stripped := stripPromQLStringLiterals(expr)
	matches := fakOpsMetricName.FindAllString(stripped, -1)
	seen := map[string]bool{}
	var out []string
	for _, m := range matches {
		if !seen[m] {
			seen[m] = true
			out = append(out, m)
		}
	}
	sort.Strings(out)
	return out
}

func stripPromQLStringLiterals(s string) string {
	var b strings.Builder
	b.Grow(len(s))
	i := 0
	for i < len(s) {
		c := s[i]
		if c == '"' || c == '\'' || c == '`' {
			quote := c
			b.WriteByte(' ')
			i++
			for i < len(s) {
				if quote != '`' && s[i] == '\\' && i+1 < len(s) {
					i += 2
					continue
				}
				if s[i] == quote {
					i++
					break
				}
				i++
			}
			continue
		}
		b.WriteByte(c)
		i++
	}
	return b.String()
}
