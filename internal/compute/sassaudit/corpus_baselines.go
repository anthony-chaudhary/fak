package sassaudit

import (
	"encoding/json"
	"sort"
	"strings"

	"github.com/anthony-chaudhary/fak/internal/compute/sasscorpus"
)

func BaselinesFromCorpus(corpus *sasscorpus.Corpus, arch string) map[string]KernelBaseline {
	baselines := make(map[string]KernelBaseline)
	if corpus == nil {
		return baselines
	}
	wantArch := normalizeArch(arch)
	for _, rec := range corpus.Kernels {
		if !strings.EqualFold(strings.TrimSpace(rec.Backend), "cuda") {
			continue
		}
		if !strings.EqualFold(strings.TrimSpace(rec.SASSDisasmStatus), "verified_nvdisasm") {
			continue
		}
		if wantArch != "" && !recordMatchesArch(rec, wantArch) {
			continue
		}
		candidate := KernelBaseline{
			MaxRegs:       launchInt(rec.Launch, "registers_per_thread"),
			MaxInsns:      extractInsnCount(rec.Launch, wantArch),
			MaxLocalBytes: launchInt(rec.Launch, "local_bytes"),
		}
		name := strings.TrimSpace(rec.KernelName)
		mangled := strings.TrimSpace(rec.SymbolMangled)
		if name != "" {
			mergeBaseline(baselines, name, candidate)
		}
		if mangled != "" && mangled != name {
			mergeBaseline(baselines, mangled, candidate)
		}
	}
	return baselines
}

func BaselinesFromEmbeddedCorpus(arch string) (map[string]KernelBaseline, error) {
	corpus, err := sasscorpus.LoadEmbedded()
	if err != nil {
		return nil, err
	}
	return BaselinesFromCorpus(corpus, arch), nil
}

func AuditConfigFromCorpus(corpus *sasscorpus.Corpus, arch string) AuditConfig {
	return AuditConfig{
		Baselines: BaselinesFromCorpus(corpus, arch),
	}
}

func mergeBaseline(dst map[string]KernelBaseline, key string, candidate KernelBaseline) {
	candidate.Kernel = key
	prev, exists := dst[key]
	if !exists {
		dst[key] = candidate
		return
	}
	if candidate.MaxRegs > prev.MaxRegs {
		prev.MaxRegs = candidate.MaxRegs
	}
	if candidate.MaxInsns > prev.MaxInsns {
		prev.MaxInsns = candidate.MaxInsns
	}
	if candidate.MaxLocalBytes > prev.MaxLocalBytes {
		prev.MaxLocalBytes = candidate.MaxLocalBytes
	}
	dst[key] = prev
}

func recordMatchesArch(rec sasscorpus.KernelRecord, wantArch string) bool {
	if archMatches(rec.ArchFloor, wantArch) {
		return true
	}
	if rec.Launch == nil {
		return false
	}
	raw, ok := rec.Launch["nvdisasm_arches_verified"]
	if !ok || raw == nil {
		return false
	}
	switch v := raw.(type) {
	case []string:
		for _, a := range v {
			if archMatches(a, wantArch) {
				return true
			}
		}
	case []any:
		for _, item := range v {
			if s, ok := item.(string); ok && archMatches(s, wantArch) {
				return true
			}
		}
	}
	return false
}

func normalizeArch(arch string) string {
	s := strings.ToLower(strings.TrimSpace(arch))
	if s == "" {
		return ""
	}
	s = strings.TrimPrefix(s, "compute_")
	if strings.HasPrefix(s, "sm") && !strings.HasPrefix(s, "sm_") {
		s = "sm_" + strings.TrimPrefix(s, "sm")
	}
	if !strings.HasPrefix(s, "sm_") && s[0] >= '0' && s[0] <= '9' {
		s = "sm_" + s
	}
	return s
}

func stripArchSuffix(norm string) string {
	if !strings.HasPrefix(norm, "sm_") {
		return norm
	}
	rest := norm[3:]
	end := len(rest)
	for end > 0 && (rest[end-1] < '0' || rest[end-1] > '9') {
		end--
	}
	if end == 0 {
		return norm
	}
	return "sm_" + rest[:end]
}

func archMatches(candidate, wantNorm string) bool {
	candNorm := normalizeArch(candidate)
	if candNorm == "" || wantNorm == "" {
		return false
	}
	if candNorm == wantNorm {
		return true
	}
	return stripArchSuffix(candNorm) == stripArchSuffix(wantNorm)
}

func extractInsnCount(launch map[string]any, wantArch string) int {
	if launch == nil {
		return 0
	}
	if wantArch != "" {
		compact := strings.ReplaceAll(wantArch, "_", "")
		if n := launchInt(launch, "nvdisasm_"+compact+"_instrs"); n > 0 {
			return n
		}
		if n := launchInt(launch, "nvdisasm_"+wantArch+"_instrs"); n > 0 {
			return n
		}
		base := stripArchSuffix(wantArch)
		if base != wantArch {
			baseCompact := strings.ReplaceAll(base, "_", "")
			if n := launchInt(launch, "nvdisasm_"+baseCompact+"_instrs"); n > 0 {
				return n
			}
			if n := launchInt(launch, "nvdisasm_"+base+"_instrs"); n > 0 {
				return n
			}
		}
	}
	if n := launchInt(launch, "nvdisasm_sm120_instrs"); n > 0 {
		return n
	}
	keys := make([]string, 0, len(launch))
	for k := range launch {
		if strings.HasPrefix(k, "nvdisasm_") && strings.HasSuffix(k, "_instrs") {
			keys = append(keys, k)
		}
	}
	sort.Strings(keys)
	best := 0
	for _, k := range keys {
		if n := launchInt(launch, k); n > best {
			best = n
		}
	}
	return best
}

func launchInt(launch map[string]any, key string) int {
	if launch == nil {
		return 0
	}
	raw, ok := launch[key]
	if !ok || raw == nil {
		return 0
	}
	switch v := raw.(type) {
	case int:
		return v
	case int64:
		return int(v)
	case int32:
		return int(v)
	case uint:
		return int(v)
	case uint64:
		return int(v)
	case uint32:
		return int(v)
	case float64:
		return int(v)
	case float32:
		return int(v)
	case json.Number:
		if n, err := v.Int64(); err == nil {
			return int(n)
		}
		if f, err := v.Float64(); err == nil {
			return int(f)
		}
	}
	return 0
}
