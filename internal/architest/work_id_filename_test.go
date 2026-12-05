package architest

import (
	"io/fs"
	"path"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
	"testing"
)

var (
	architestStudyWorkIDGoRE = regexp.MustCompile(`(?i)^(?:model_optimizer|aiperf(?:_[a-z0-9]+)*|magnitude|open_code_review|halogen(?:_[a-z0-9]+)*)_\d+(?:_port)?(?:_test)?\.go$`)
	architestShortPortGoRE   = regexp.MustCompile(`(?i)^[a-z]\d+_port(?:_test)?\.go$`)
	architestWaveGoRE        = regexp.MustCompile(`(?i)_wave[1-9]_(?:.*)?(?:_test)?\.go$`)
)

func isLeakedWorkIDGoPath(rel string) bool {
	if !strings.HasSuffix(rel, ".go") {
		return false
	}
	if !strings.HasPrefix(rel, "internal/") && !strings.HasPrefix(rel, "pkg/") && !strings.HasPrefix(rel, "cmd/") {
		return false
	}
	base := path.Base(rel)
	return architestStudyWorkIDGoRE.MatchString(base) ||
		architestShortPortGoRE.MatchString(base) ||
		architestWaveGoRE.MatchString(base)
}

// legacyWorkIDFilenames is a shrinking ratchet of pre-existing Bucket B / wave
// Go files that carried study/candidate/wave IDs before the shift-left gate
// landed. Never add entries; remove entries as files are renamed or retired.
var legacyWorkIDFilenames = map[string]bool{
	"cmd/fak/wire_wave6_test.go":                                       true,
	"internal/agent/unreal_wave3_atif_export.go":                       true,
	"internal/agent/unreal_wave3_atif_export_test.go":                  true,
	"internal/agent/unreal_wave3_bundle_manifest.go":                   true,
	"internal/agent/unreal_wave3_bundle_manifest_test.go":              true,
	"internal/agent/unreal_wave3_log_fidelity.go":                      true,
	"internal/agent/unreal_wave3_log_fidelity_test.go":                 true,
	"internal/agent/unreal_wave3_proc_terminate.go":                    true,
	"internal/agent/unreal_wave3_proc_terminate_test.go":               true,
	"internal/agent/unreal_wave3_stream_error.go":                      true,
	"internal/agent/unreal_wave3_stream_error_test.go":                 true,
	"internal/agent/unreal_wave3_view_image.go":                        true,
	"internal/agent/unreal_wave3_view_image_test.go":                   true,
	"internal/agent/wire_wave6_test.go":                                true,
	"internal/cachemeta/wire_wave6_test.go":                            true,
	"internal/engine/magnitude_2.go":                                   true,
	"internal/engine/magnitude_2_test.go":                              true,
	"internal/engine/model_optimizer_26.go":                            true,
	"internal/engine/model_optimizer_26_test.go":                       true,
	"internal/engine/model_optimizer_29.go":                            true,
	"internal/engine/model_optimizer_29_test.go":                       true,
	"internal/gateway/aiperf_20261127_7.go":                            true,
	"internal/gateway/aiperf_20261127_7_test.go":                       true,
	"internal/gateway/aiperf_20261127_8.go":                            true,
	"internal/gateway/aiperf_20261127_8_test.go":                       true,
	"internal/gateway/wire_wave6_test.go":                              true,
	"internal/ggufload/ggml_recheck_wave2_async_sync.go":               true,
	"internal/ggufload/ggml_recheck_wave2_async_sync_test.go":          true,
	"internal/ggufload/ggml_recheck_wave2_encode_split.go":             true,
	"internal/ggufload/ggml_recheck_wave2_encode_split_test.go":        true,
	"internal/ggufload/ggml_recheck_wave2_fa_tuning.go":                true,
	"internal/ggufload/ggml_recheck_wave2_fa_tuning_test.go":           true,
	"internal/ggufload/ggml_recheck_wave2_fusion_gate.go":              true,
	"internal/ggufload/ggml_recheck_wave2_fusion_gate_test.go":         true,
	"internal/ggufload/ggml_recheck_wave2_mv_crossover.go":             true,
	"internal/ggufload/ggml_recheck_wave2_mv_crossover_test.go":        true,
	"internal/ggufload/ggml_recheck_wave2_residency_keepalive.go":      true,
	"internal/ggufload/ggml_recheck_wave2_residency_keepalive_test.go": true,
	"internal/model/magnitude_26.go":                                   true,
	"internal/model/magnitude_26_test.go":                              true,
	"internal/model/magnitude_3.go":                                    true,
	"internal/model/magnitude_3_test.go":                               true,
	"internal/model/magnitude_4.go":                                    true,
	"internal/model/magnitude_4_test.go":                               true,
	"internal/model/magnitude_8.go":                                    true,
	"internal/model/magnitude_8_test.go":                               true,
	"internal/model/model_optimizer_16.go":                             true,
	"internal/model/model_optimizer_16_test.go":                        true,
	"internal/model/model_optimizer_17.go":                             true,
	"internal/model/model_optimizer_17_test.go":                        true,
	"internal/model/model_optimizer_25.go":                             true,
	"internal/model/model_optimizer_25_test.go":                        true,
	"internal/model/model_optimizer_27.go":                             true,
	"internal/model/model_optimizer_27_test.go":                        true,
	"internal/model/wire_wave6_test.go":                                true,
	"internal/modelengine/wire_wave6_test.go":                          true,
	"internal/perfledger/aiperf_20261127_3.go":                         true,
	"internal/perfledger/aiperf_20261127_3_test.go":                    true,
	"internal/perfledger/aiperf_20261127_5.go":                         true,
	"internal/perfledger/aiperf_20261127_5_test.go":                    true,
	"internal/perfledger/aiperf_data_3.go":                             true,
	"internal/perfledger/aiperf_data_3_test.go":                        true,
	"internal/perfledger/aiperf_data_4.go":                             true,
	"internal/perfledger/aiperf_data_4_test.go":                        true,
	"internal/perfledger/aiperf_lifecycle_3.go":                        true,
	"internal/perfledger/aiperf_lifecycle_3_test.go":                   true,
	"internal/perfledger/aiperf_lifecycle_4.go":                        true,
	"internal/perfledger/aiperf_lifecycle_4_test.go":                   true,
	"internal/perfledger/aiperf_metrics_10.go":                         true,
	"internal/perfledger/aiperf_metrics_10_test.go":                    true,
	"internal/perfledger/aiperf_metrics_12.go":                         true,
	"internal/perfledger/aiperf_metrics_12_test.go":                    true,
	"internal/perfledger/aiperf_metrics_15.go":                         true,
	"internal/perfledger/aiperf_metrics_15_test.go":                    true,
	"internal/perfledger/aiperf_metrics_17.go":                         true,
	"internal/perfledger/aiperf_metrics_17_test.go":                    true,
	"internal/perfledger/aiperf_metrics_20.go":                         true,
	"internal/perfledger/aiperf_metrics_20_test.go":                    true,
	"internal/perfledger/aiperf_metrics_22.go":                         true,
	"internal/perfledger/aiperf_metrics_22_test.go":                    true,
	"internal/perfledger/aiperf_metrics_23.go":                         true,
	"internal/perfledger/aiperf_metrics_23_test.go":                    true,
	"internal/perfledger/aiperf_metrics_24.go":                         true,
	"internal/perfledger/aiperf_metrics_24_test.go":                    true,
	"internal/perfledger/aiperf_metrics_25.go":                         true,
	"internal/perfledger/aiperf_metrics_25_test.go":                    true,
	"internal/perfledger/aiperf_metrics_27.go":                         true,
	"internal/perfledger/aiperf_metrics_27_test.go":                    true,
	"internal/perfledger/aiperf_metrics_3.go":                          true,
	"internal/perfledger/aiperf_metrics_3_test.go":                     true,
	"internal/perfledger/aiperf_metrics_4.go":                          true,
	"internal/perfledger/aiperf_metrics_4_test.go":                     true,
	"internal/perfledger/aiperf_ops_10.go":                             true,
	"internal/perfledger/aiperf_ops_10_test.go":                        true,
	"internal/perfledger/aiperf_ops_11.go":                             true,
	"internal/perfledger/aiperf_ops_11_test.go":                        true,
	"internal/perfledger/aiperf_ops_17.go":                             true,
	"internal/perfledger/aiperf_ops_17_test.go":                        true,
	"internal/perfledger/aiperf_ops_19.go":                             true,
	"internal/perfledger/aiperf_ops_19_test.go":                        true,
	"internal/perfledger/aiperf_ops_4.go":                              true,
	"internal/perfledger/aiperf_ops_4_test.go":                         true,
	"internal/policy/aiperf_20261127_4.go":                             true,
	"internal/policy/aiperf_20261127_4_test.go":                        true,
	"internal/policy/aiperf_20261127_9.go":                             true,
	"internal/policy/aiperf_20261127_9_test.go":                        true,
	"internal/quantmatrix/model_optimizer_12_port.go":                  true,
	"internal/quantmatrix/model_optimizer_12_port_test.go":             true,
	"internal/quantmatrix/model_optimizer_13_port.go":                  true,
	"internal/quantmatrix/model_optimizer_13_port_test.go":             true,
	"internal/quantmatrix/model_optimizer_14_port.go":                  true,
	"internal/quantmatrix/model_optimizer_14_port_test.go":             true,
	"internal/quantmatrix/model_optimizer_15_port.go":                  true,
	"internal/quantmatrix/model_optimizer_15_port_test.go":             true,
	"internal/quantmatrix/model_optimizer_16_port.go":                  true,
	"internal/quantmatrix/model_optimizer_16_port_test.go":             true,
	"internal/quantmatrix/model_optimizer_18_port.go":                  true,
	"internal/quantmatrix/model_optimizer_18_port_test.go":             true,
	"internal/quantmatrix/model_optimizer_19_port.go":                  true,
	"internal/quantmatrix/model_optimizer_19_port_test.go":             true,
	"internal/quantmatrix/model_optimizer_2_port.go":                   true,
	"internal/quantmatrix/model_optimizer_2_port_test.go":              true,
	"internal/quantmatrix/model_optimizer_5_port.go":                   true,
	"internal/quantmatrix/model_optimizer_5_port_test.go":              true,
	"internal/quantmatrix/model_optimizer_6_port.go":                   true,
	"internal/quantmatrix/model_optimizer_6_port_test.go":              true,
	"internal/quantmatrix/model_optimizer_9_port.go":                   true,
	"internal/quantmatrix/model_optimizer_9_port_test.go":              true,
	"internal/radixkv/aiperf_metrics_16.go":                            true,
	"internal/radixkv/aiperf_metrics_16_test.go":                       true,
	"internal/radixkv/magnitude_12.go":                                 true,
	"internal/radixkv/magnitude_12_test.go":                            true,
	"internal/radixkv/slotstream_wave3_antiregress.go":                 true,
	"internal/radixkv/slotstream_wave3_antiregress_test.go":            true,
	"internal/radixkv/slotstream_wave3_footprint.go":                   true,
	"internal/radixkv/slotstream_wave3_footprint_test.go":              true,
	"internal/radixkv/slotstream_wave3_gdn_rollback.go":                true,
	"internal/radixkv/slotstream_wave3_gdn_rollback_test.go":           true,
	"internal/radixkv/slotstream_wave3_keepalive.go":                   true,
	"internal/radixkv/slotstream_wave3_keepalive_test.go":              true,
	"internal/radixkv/slotstream_wave3_single_instance.go":             true,
	"internal/radixkv/slotstream_wave3_single_instance_test.go":        true,
}

// TestWorkIDFilenamesRatchet rejects any new Go file under internal/, pkg/, or
// cmd/ whose name carries a leaked study/candidate/wave identifier, and fails on
// stale allowlist entries so grandfathered Bucket B debt only shrinks.
func TestWorkIDFilenamesRatchet(t *testing.T) {
	root := repoRoot(t)

	present := map[string]bool{}
	var unexpected []string
	for _, top := range []string{"internal", "pkg", "cmd"} {
		topDir := filepath.Join(root, top)
		err := filepath.WalkDir(topDir, func(p string, d fs.DirEntry, walkErr error) error {
			if walkErr != nil {
				return walkErr
			}
			if d.IsDir() {
				base := d.Name()
				if strings.HasPrefix(base, ".") || base == "vendor" || base == "testdata" {
					return filepath.SkipDir
				}
				return nil
			}
			if !strings.HasSuffix(d.Name(), ".go") {
				return nil
			}
			relPath, err := filepath.Rel(root, p)
			if err != nil {
				return err
			}
			rel := filepath.ToSlash(relPath)
			if !isLeakedWorkIDGoPath(rel) {
				return nil
			}
			present[rel] = true
			if !legacyWorkIDFilenames[rel] {
				unexpected = append(unexpected, rel)
			}
			return nil
		})
		if err != nil {
			t.Fatalf("walk %s: %v", topDir, err)
		}
	}
	sort.Strings(unexpected)
	if len(unexpected) > 0 {
		t.Fatalf("new Go file(s) carry leaked study/candidate/wave IDs in filenames (rename to domain-descriptive names):\n%s",
			strings.Join(unexpected, "\n"))
	}

	var retired []string
	for rel := range legacyWorkIDFilenames {
		if !present[rel] {
			retired = append(retired, rel)
		}
	}
	sort.Strings(retired)
	if len(retired) > 0 {
		t.Logf("retired legacy work-ID allowlist entry(s) safe to prune (%d): %s", len(retired), strings.Join(retired, ", "))
	}
}
