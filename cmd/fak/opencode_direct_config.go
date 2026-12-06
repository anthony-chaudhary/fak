package main

import (
	"encoding/json"
	"net/http"
	"os"
	"strings"
	"time"

	"github.com/anthony-chaudhary/fak/internal/projectassets"
)

func buildOpencodeDirectSessionConfig(baseURL, modelID string, getenv func(string) string) ([]byte, string, error) {
	if getenv == nil {
		getenv = func(string) string { return "" }
	}
	trimmedBase := strings.TrimSpace(baseURL)
	cleanModel := guardOpenCodeModelName(strings.TrimSpace(modelID))
	advertised := discoverOpencodeDirectModelLimits(trimmedBase, cleanModel)
	if cleanModel == "" && advertised.ID != "" {
		cleanModel = guardOpenCodeModelName(advertised.ID)
	}

	raw, err := projectassets.GenerateOpenCodeConfig(trimmedBase, cleanModel)
	if err != nil {
		return nil, "", err
	}
	var config map[string]any
	if err := json.Unmarshal(raw, &config); err != nil {
		return nil, "", err
	}

	effectiveModel := cleanModel
	if effectiveModel == "" {
		if m, ok := config["model"].(string); ok {
			effectiveModel = guardOpenCodeModelName(m)
		}
	}
	if effectiveModel == "" {
		effectiveModel = projectassets.DefaultOpenCodeModelID
	}
	if advertised.Context <= 0 && advertised.ID != effectiveModel {
		if probe := discoverOpencodeDirectModelLimits(trimmedBase, effectiveModel); probe.Context > 0 {
			advertised = probe
		}
	}

	qualifiedModel := guardOpenCodeLegacyProviderID + "/" + effectiveModel
	config["model"] = qualifiedModel
	config["small_model"] = qualifiedModel

	userConfig := readOpencodeDirectUserConfig(getenv)
	userCtx, userOut := extractOpencodeDirectUserModelLimits(userConfig, getenv, effectiveModel)

	providerMap, _ := config["provider"].(map[string]any)
	if providerMap == nil {
		providerMap = make(map[string]any)
		config["provider"] = providerMap
	}
	fakProvider, _ := providerMap[guardOpenCodeLegacyProviderID].(map[string]any)
	if fakProvider == nil {
		fakProvider = make(map[string]any)
		providerMap[guardOpenCodeLegacyProviderID] = fakProvider
	}
	modelsMap, _ := fakProvider["models"].(map[string]any)
	if modelsMap == nil {
		modelsMap = make(map[string]any)
		fakProvider["models"] = modelsMap
	}
	mergeOpenCodeModel(modelsMap, effectiveModel)
	if modelEntry, ok := modelsMap[effectiveModel].(map[string]any); ok && modelEntry != nil {
		if lim := effectiveOpencodeDirectLimits(userCtx, userOut, advertised); lim != nil {
			modelEntry["limit"] = lim
		} else {
			delete(modelEntry, "limit")
		}
	}

	if userAgents, ok := userConfig["agent"].(map[string]any); ok && len(userAgents) > 0 {
		configAgents, _ := config["agent"].(map[string]any)
		if configAgents == nil {
			configAgents = make(map[string]any)
			config["agent"] = configAgents
		}
		for name, spec := range userAgents {
			if _, exists := configAgents[name]; !exists {
				configAgents[name] = spec
			}
		}
	}
	// Bind explicit subagent model pins to the selected direct route without altering disk files.
	guardOpenCodeSubagentOverlay(config, qualifiedModel, getenv)

	encoded, err := json.MarshalIndent(config, "", "  ")
	if err != nil {
		return nil, "", err
	}
	encoded, err = openCodeConfigWithSessionHeader(encoded, guardOpenCodeLegacyProviderID, newLaunchSessionID("opencode"))
	if err != nil {
		return nil, "", err
	}
	return encoded, effectiveModel, nil
}

func discoverOpencodeDirectModelLimits(baseURL, modelID string) guardOpenCodeModelLimits {
	trimmed := strings.TrimRight(strings.TrimSpace(baseURL), "/")
	if trimmed == "" {
		return guardOpenCodeModelLimits{}
	}
	root := strings.TrimSuffix(trimmed, "/v1")
	client := &http.Client{Timeout: 500 * time.Millisecond}
	resp, err := client.Get(root + "/v1/models")
	if err != nil {
		return guardOpenCodeModelLimits{}
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return guardOpenCodeModelLimits{}
	}
	var roster struct {
		Data []guardOpenCodeModelLimits `json:"data"`
	}
	if json.NewDecoder(resp.Body).Decode(&roster) != nil {
		return guardOpenCodeModelLimits{}
	}
	for _, row := range roster.Data {
		if modelID != "" && row.ID == modelID {
			return sanitizeOpencodeDirectModelLimits(row)
		}
	}
	if modelID == "" && len(roster.Data) > 0 {
		return sanitizeOpencodeDirectModelLimits(roster.Data[0])
	}
	return guardOpenCodeModelLimits{}
}

func sanitizeOpencodeDirectModelLimits(row guardOpenCodeModelLimits) guardOpenCodeModelLimits {
	if row.Context <= 0 {
		return guardOpenCodeModelLimits{ID: row.ID}
	}
	if row.Output < 0 {
		row.Output = 0
	}
	return row
}

func deriveOpencodeDirectOutputLimit(ctx int) int {
	out := ctx / 4
	if out > 8192 {
		out = 8192
	}
	if out < 512 {
		out = 512
	}
	if out > ctx {
		out = ctx
	}
	return out
}

func effectiveOpencodeDirectLimits(userCtx, userOut int, advertised guardOpenCodeModelLimits) map[string]any {
	if advertised.Context > 0 {
		effCtx := advertised.Context
		if userCtx > 0 && userCtx < effCtx {
			effCtx = userCtx
		}
		effOut := advertised.Output
		if effOut <= 0 || effOut > advertised.Context {
			effOut = deriveOpencodeDirectOutputLimit(advertised.Context)
		}
		if userOut > 0 && userOut < effOut {
			effOut = userOut
		}
		if effOut > effCtx {
			effOut = effCtx
		}
		if effOut <= 0 {
			effOut = 1
		}
		return map[string]any{"context": effCtx, "output": effOut}
	}
	if userCtx <= 0 && userOut <= 0 {
		return nil
	}
	lim := make(map[string]any)
	if userCtx > 0 {
		lim["context"] = userCtx
	}
	if userOut > 0 {
		out := userOut
		if userCtx > 0 && out > userCtx {
			out = userCtx
		}
		lim["output"] = out
	}
	return lim
}

func readOpencodeDirectUserConfig(getenv func(string) string) map[string]any {
	raw := strings.TrimSpace(getenv("OPENCODE_CONFIG_CONTENT"))
	if raw == "" {
		return nil
	}
	var parsed map[string]any
	if json.Unmarshal([]byte(raw), &parsed) != nil {
		return nil
	}
	return parsed
}

func extractOpencodeDirectUserModelLimits(userCfg map[string]any, getenv func(string) string, modelID string) (int, int) {
	var minCtx, minOut int
	mergeDoc := func(doc map[string]any) {
		ctx, out := extractLimitFromOpencodeDoc(doc, modelID)
		if ctx > 0 && (minCtx == 0 || ctx < minCtx) {
			minCtx = ctx
		}
		if out > 0 && (minOut == 0 || out < minOut) {
			minOut = out
		}
	}
	for _, path := range guardOpenCodeDiskConfigPaths(getenv) {
		raw, err := os.ReadFile(path)
		if err != nil {
			continue
		}
		var doc map[string]any
		if json.Unmarshal(raw, &doc) == nil && doc != nil {
			mergeDoc(doc)
		}
	}
	if userCfg != nil {
		mergeDoc(userCfg)
	}
	return minCtx, minOut
}

func extractLimitFromOpencodeDoc(doc map[string]any, modelID string) (int, int) {
	providers, _ := doc["provider"].(map[string]any)
	fakProv, _ := providers[guardOpenCodeLegacyProviderID].(map[string]any)
	models, _ := fakProv["models"].(map[string]any)
	entry, _ := models[modelID].(map[string]any)
	lim, _ := entry["limit"].(map[string]any)
	if lim == nil {
		return 0, 0
	}
	return opencodeJSONInt(lim["context"]), opencodeJSONInt(lim["output"])
}

func opencodeJSONInt(v any) int {
	switch n := v.(type) {
	case float64:
		if n > 0 {
			return int(n)
		}
	case int:
		if n > 0 {
			return n
		}
	}
	return 0
}
