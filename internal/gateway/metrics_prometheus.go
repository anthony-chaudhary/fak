package gateway

import (
	"fmt"
	"strconv"
	"strings"
)

func writeHelpType(b *strings.Builder, name, help, typ string) {
	fmt.Fprintf(b, "# HELP %s %s\n", name, help)
	fmt.Fprintf(b, "# TYPE %s %s\n", name, typ)
}

func writeCounter(b *strings.Builder, name, help string, n int64) {
	writeHelpType(b, name, help, "counter")
	fmt.Fprintf(b, "%s %d\n", name, n)
}

func writeKeyedFamily[R any](b *strings.Builder, name, help, typ string, rows []R, labels func(R) string, value func(R) any) {
	writeHelpType(b, name, help, typ)
	for _, row := range rows {
		fmt.Fprintf(b, "%s{%s} %d\n", name, labels(row), value(row))
	}
}

func writeHistogram(b *strings.Builder, name, baseLabels string, s latencySnapshot) {
	lead := baseLabels
	if lead != "" {
		lead += ","
	}
	for i, le := range gatewayLatencyBuckets {
		fmt.Fprintf(b, "%s_bucket{%sle=\"%s\"} %d\n", name, lead, promQuote(promFloat(le)), s.buckets[i])
	}
	fmt.Fprintf(b, "%s_bucket{%sle=\"+Inf\"} %d\n", name, lead, s.count)
	if baseLabels == "" {
		fmt.Fprintf(b, "%s_sum %s\n", name, promFloat(s.sum))
		fmt.Fprintf(b, "%s_count %d\n", name, s.count)
	} else {
		fmt.Fprintf(b, "%s_sum{%s} %s\n", name, baseLabels, promFloat(s.sum))
		fmt.Fprintf(b, "%s_count{%s} %d\n", name, baseLabels, s.count)
	}
}

func writeTokenHistogram(b *strings.Builder, name, baseLabels string, s tokenHistogramSnapshot) {
	lead := baseLabels
	if lead != "" {
		lead += ","
	}
	for i, le := range s.edges {
		fmt.Fprintf(b, "%s_bucket{%sle=\"%s\"} %d\n", name, lead, promQuote(promFloat(le)), s.buckets[i])
	}
	fmt.Fprintf(b, "%s_bucket{%sle=\"+Inf\"} %d\n", name, lead, s.count)
	if baseLabels == "" {
		fmt.Fprintf(b, "%s_sum %d\n", name, s.sum)
		fmt.Fprintf(b, "%s_count %d\n", name, s.count)
	} else {
		fmt.Fprintf(b, "%s_sum{%s} %d\n", name, baseLabels, s.sum)
		fmt.Fprintf(b, "%s_count{%s} %d\n", name, baseLabels, s.count)
	}
}

func promFloat(v float64) string {
	return strconv.FormatFloat(v, 'g', -1, 64)
}

func promQuote(s string) string {
	s = strings.ReplaceAll(s, `\`, `\\`)
	s = strings.ReplaceAll(s, "\n", `\n`)
	s = strings.ReplaceAll(s, `"`, `\"`)
	return s
}
