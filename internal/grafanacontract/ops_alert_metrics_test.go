package grafanacontract

import (
	"reflect"
	"slices"
	"testing"
)

func TestExtractFakOpsMetricNames(t *testing.T) {
	cases := []struct {
		name string
		expr string
		want []string
	}{
		{
			name: "quoted job label ignored",
			expr: `up{job="fak_ops_workers"} == 0`,
			want: nil,
		},
		{
			name: "plain metric",
			expr: `fak_ops_partial == 1`,
			want: []string{"fak_ops_partial"},
		},
		{
			name: "metrics and quoted labels mixed",
			expr: `fak_ops_issues_net_per_hour{window="24h",job="fak_ops_workers"} > 0 and fak_ops_throughput_up == 1`,
			want: []string{"fak_ops_issues_net_per_hour", "fak_ops_throughput_up"},
		},
		{
			name: "escaped single and backtick strings stripped",
			expr: `fak_ops_a{x="a\"fak_ops_fake\"",y='fak_ops_single',z=` + "`fak_ops_raw`" + `} + fak_ops_a`,
			want: []string{"fak_ops_a"},
		},
		{
			name: "adjacent quoted label does not merge tokens",
			expr: `fak_ops_b{job=~"fak_ops_workers"} > 0`,
			want: []string{"fak_ops_b"},
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got := ExtractFakOpsMetricNames(tc.expr)
			if !reflect.DeepEqual(got, tc.want) {
				t.Errorf("ExtractFakOpsMetricNames(%q) = %v, want %v", tc.expr, got, tc.want)
			}
		})
	}
}

func TestPrivateOpsExporterPaths(t *testing.T) {
	paths := PrivateOpsExporterPaths()
	if !slices.Contains(paths, "cmd/fak-sync/sync_b_ops_throughput_render.go") {
		t.Fatalf("missing throughput render exporter path: %v", paths)
	}
	paths[0] = "mutated"
	fresh := PrivateOpsExporterPaths()
	if fresh[0] == "mutated" {
		t.Fatalf("PrivateOpsExporterPaths returned shared slice")
	}
}
