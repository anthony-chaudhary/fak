package ggufload

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
)

// DrafterLineage identifies the drafter model family resolved from config.json.
type DrafterLineage string

const (
	DrafterLineageDSpark  DrafterLineage = "dspark"
	DrafterLineageDFlash  DrafterLineage = "dflash"
	DrafterLineageDFlash2 DrafterLineage = "dflash2"
	DrafterLineageDSpine  DrafterLineage = "dspine"
)

const (
	DrafterLoopDSpark = "dspark"
	DrafterLoopDFlash = "dflash"
)

type drafterConfigSchema struct {
	Architectures []string         `json:"architectures"`
	MarkovRank    *json.RawMessage `json:"markov_rank"`
	DFlashConfig  *struct {
		MarkovRank               *json.RawMessage `json:"markov_rank"`
		ProjectorType            string           `json:"projector_type"`
		SelectedPrefixCodeBridge *json.RawMessage `json:"selected_prefix_code_bridge"`
	} `json:"dflash_config"`
}

func hasNonNullJSON(raw *json.RawMessage) bool {
	if raw == nil {
		return false
	}
	s := strings.TrimSpace(string(*raw))
	return s != "" && s != "null"
}

func isGGUFDrafterRef(ref string) bool {
	low := strings.ToLower(strings.TrimSpace(ref))
	return strings.HasPrefix(low, "gguf:") || strings.HasSuffix(low, ".gguf")
}

// ClassifyDrafterConfig determines the speculative loop mode ("dspark" or
// "dflash") and drafter lineage from drafterRef and config.json bytes alone.
// Unreadable or unrecognized configs preserve the historical "dspark" default.
func ClassifyDrafterConfig(drafterRef string, cfgJSON []byte) (loopMode string, lineage DrafterLineage) {
	if isGGUFDrafterRef(drafterRef) {
		return DrafterLoopDSpark, DrafterLineageDSpark
	}
	if len(cfgJSON) == 0 {
		return DrafterLoopDSpark, DrafterLineageDSpark
	}
	var cfg drafterConfigSchema
	if err := json.Unmarshal(cfgJSON, &cfg); err != nil {
		return DrafterLoopDSpark, DrafterLineageDSpark
	}

	// Every DSpark packaging ships markov_rank (top-level or in dflash_config),
	// and SpecForge DSpark heads additionally tag dflash_config.projector_type.
	if hasNonNullJSON(cfg.MarkovRank) {
		return DrafterLoopDSpark, DrafterLineageDSpark
	}
	if cfg.DFlashConfig != nil {
		if hasNonNullJSON(cfg.DFlashConfig.MarkovRank) || strings.TrimSpace(cfg.DFlashConfig.ProjectorType) != "" {
			return DrafterLoopDSpark, DrafterLineageDSpark
		}
		if hasNonNullJSON(cfg.DFlashConfig.SelectedPrefixCodeBridge) {
			return DrafterLoopDFlash, DrafterLineageDSpine
		}
	}

	for _, arch := range cfg.Architectures {
		switch arch {
		case "DSpineDraftModel":
			return DrafterLoopDFlash, DrafterLineageDSpine
		case "DFlash2DraftModel":
			return DrafterLoopDFlash, DrafterLineageDFlash2
		case "DFlashDraftModel":
			return DrafterLoopDFlash, DrafterLineageDFlash
		}
	}

	return DrafterLoopDSpark, DrafterLineageDSpark
}

// ResolveDrafterMode resolves the speculative loop mode for --drafter under
// explicitMode (e.g. "auto"). It inspects only config.json via fetchConfig
// (never loading weights) and falls back to "dspark" if config.json cannot be
// read.
func ResolveDrafterMode(explicitMode, drafterRef string, fetchConfig func(ref string) ([]byte, error)) (loopMode string, lineage DrafterLineage) {
	mode := strings.ToLower(strings.TrimSpace(explicitMode))
	if mode != "" && mode != "auto" {
		if isGGUFDrafterRef(drafterRef) {
			return mode, DrafterLineageDSpark
		}
		if fetchConfig != nil && drafterRef != "" {
			if cfg, err := fetchConfig(drafterRef); err == nil {
				_, lin := ClassifyDrafterConfig(drafterRef, cfg)
				return mode, lin
			}
		}
		return mode, ""
	}
	if strings.TrimSpace(drafterRef) == "" || isGGUFDrafterRef(drafterRef) {
		return DrafterLoopDSpark, DrafterLineageDSpark
	}
	if fetchConfig == nil {
		return DrafterLoopDSpark, DrafterLineageDSpark
	}
	cfg, err := fetchConfig(drafterRef)
	if err != nil {
		return DrafterLoopDSpark, DrafterLineageDSpark
	}
	return ClassifyDrafterConfig(drafterRef, cfg)
}

// ReadLocalDrafterConfig reads config.json from a local drafter directory or
// directly from a .json file path.
func ReadLocalDrafterConfig(drafterPath string) ([]byte, error) {
	info, err := os.Stat(drafterPath)
	if err != nil {
		return nil, err
	}
	target := drafterPath
	if info.IsDir() {
		target = filepath.Join(drafterPath, "config.json")
	}
	return os.ReadFile(target)
}
