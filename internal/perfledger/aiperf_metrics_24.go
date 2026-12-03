package perfledger

import (
	"errors"
	"fmt"
	"math"
	"sort"
	"strconv"
	"strings"
)

// PromMetricKind identifies a Prometheus exposition metric family type.
type PromMetricKind string

const (
	PromSummary PromMetricKind = "summary"
	PromGauge   PromMetricKind = "gauge"
	PromCounter PromMetricKind = "counter"
)

// ErrInvalidPromMetricName is returned when a metric name is empty or contains
// characters outside the Prometheus metric name alphabet.
var ErrInvalidPromMetricName = errors.New("perfledger: invalid prometheus metric name")

// PromQuantile pairs a quantile rank in [0, 1] with its computed value.
type PromQuantile struct {
	Quantile float64
	Value    float64
}

// PromStat represents one computed benchmark metric to format as Prometheus
// exposition text without a live-collector registry.
type PromStat struct {
	Name      string
	Help      string
	Kind      PromMetricKind
	Labels    map[string]string
	Value     float64
	Sum       float64
	Count     uint64
	Quantiles []PromQuantile
}

// FormatPrometheusExposition renders computed benchmark stats as deterministic
// Prometheus text exposition format (summary + quantile labels + _sum/_count,
// plus gauge/counter stat lines) without requiring a live-collector registry.
func FormatPrometheusExposition(namespace string, stats []PromStat) (string, error) {
	if len(stats) == 0 {
		return "", nil
	}

	type family struct {
		fqName string
		help   string
		kind   PromMetricKind
		items  []PromStat
	}

	families := make(map[string]*family)
	var order []string

	for _, st := range stats {
		fqName := st.Name
		if namespace != "" {
			fqName = namespace + "_" + st.Name
		}
		if !isValidPromName(fqName) {
			return "", fmt.Errorf("%w: %q", ErrInvalidPromMetricName, fqName)
		}
		kind := st.Kind
		if kind == "" {
			kind = PromGauge
		}
		fam, ok := families[fqName]
		if !ok {
			fam = &family{
				fqName: fqName,
				help:   st.Help,
				kind:   kind,
			}
			families[fqName] = fam
			order = append(order, fqName)
		}
		fam.items = append(fam.items, st)
	}

	sort.Strings(order)

	var b strings.Builder
	for i, fqName := range order {
		if i > 0 {
			b.WriteByte('\n')
		}
		fam := families[fqName]
		if fam.help != "" {
			b.WriteString("# HELP ")
			b.WriteString(fqName)
			b.WriteByte(' ')
			b.WriteString(escapePromHelp(fam.help))
			b.WriteByte('\n')
		}
		b.WriteString("# TYPE ")
		b.WriteString(fqName)
		b.WriteByte(' ')
		b.WriteString(string(fam.kind))
		b.WriteByte('\n')

		for _, item := range fam.items {
			switch fam.kind {
			case PromSummary:
				qs := append([]PromQuantile(nil), item.Quantiles...)
				sort.Slice(qs, func(a, c int) bool {
					return qs[a].Quantile < qs[c].Quantile
				})
				for _, q := range qs {
					qStr := strconv.FormatFloat(q.Quantile, 'g', -1, 64)
					b.WriteString(fqName)
					b.WriteString(formatPromLabels(item.Labels, "quantile", qStr))
					b.WriteByte(' ')
					b.WriteString(formatPromFloat(q.Value))
					b.WriteByte('\n')
				}
				lbls := formatPromLabels(item.Labels, "", "")
				b.WriteString(fqName)
				b.WriteString("_sum")
				b.WriteString(lbls)
				b.WriteByte(' ')
				b.WriteString(formatPromFloat(item.Sum))
				b.WriteByte('\n')

				b.WriteString(fqName)
				b.WriteString("_count")
				b.WriteString(lbls)
				b.WriteByte(' ')
				b.WriteString(strconv.FormatUint(item.Count, 10))
				b.WriteByte('\n')

			default:
				b.WriteString(fqName)
				b.WriteString(formatPromLabels(item.Labels, "", ""))
				b.WriteByte(' ')
				b.WriteString(formatPromFloat(item.Value))
				b.WriteByte('\n')
			}
		}
	}

	return b.String(), nil
}

func isValidPromName(name string) bool {
	if name == "" {
		return false
	}
	for i := 0; i < len(name); i++ {
		c := name[i]
		isAlpha := (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_' || c == ':'
		isDigit := c >= '0' && c <= '9'
		if i == 0 && !isAlpha {
			return false
		}
		if !isAlpha && !isDigit {
			return false
		}
	}
	return true
}

func escapePromHelp(s string) string {
	s = strings.ReplaceAll(s, `\`, `\\`)
	s = strings.ReplaceAll(s, "\n", `\n`)
	return s
}

func escapePromLabelValue(s string) string {
	s = strings.ReplaceAll(s, `\`, `\\`)
	s = strings.ReplaceAll(s, `"`, `\"`)
	s = strings.ReplaceAll(s, "\n", `\n`)
	return s
}

func formatPromLabels(labels map[string]string, extraKey, extraVal string) string {
	n := len(labels)
	if extraKey != "" {
		n++
	}
	if n == 0 {
		return ""
	}
	keys := make([]string, 0, n)
	for k := range labels {
		if k == extraKey {
			continue
		}
		keys = append(keys, k)
	}
	if extraKey != "" {
		keys = append(keys, extraKey)
	}
	sort.Strings(keys)

	var b strings.Builder
	b.WriteByte('{')
	for i, k := range keys {
		if i > 0 {
			b.WriteByte(',')
		}
		val := labels[k]
		if k == extraKey {
			val = extraVal
		}
		b.WriteString(k)
		b.WriteString(`="`)
		b.WriteString(escapePromLabelValue(val))
		b.WriteByte('"')
	}
	b.WriteByte('}')
	return b.String()
}

func formatPromFloat(v float64) string {
	switch {
	case math.IsNaN(v):
		return "NaN"
	case math.IsInf(v, 1):
		return "+Inf"
	case math.IsInf(v, -1):
		return "-Inf"
	default:
		return strconv.FormatFloat(v, 'g', -1, 64)
	}
}
