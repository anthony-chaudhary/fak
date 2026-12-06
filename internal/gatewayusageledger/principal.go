package gatewayusageledger

import "strings"

func FoldByPrincipal(rows []Row) map[string]Counters {
	out := map[string]Counters{}
	for _, r := range rows {
		p := strings.TrimSpace(r.Principal)
		if p == "" {
			continue
		}
		acc := out[p]
		_ = sumCounters(&acc, r.Counters)
		out[p] = acc
	}
	return out
}
