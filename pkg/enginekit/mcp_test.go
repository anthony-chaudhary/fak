package enginekit

import (
	"bytes"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"testing"
)

func postMCP(t *testing.T, client *http.Client, baseURL string, id any, method string, params any) mcpResponse {
	t.Helper()
	payload := map[string]any{
		"jsonrpc": "2.0",
		"id":      id,
		"method":  method,
	}
	if params != nil {
		payload["params"] = params
	}
	raw, err := json.Marshal(payload)
	if err != nil {
		t.Fatalf("marshal %s: %v", method, err)
	}
	resp, err := client.Post(baseURL+"/v1/engine/mcp", "application/json", bytes.NewReader(raw))
	if err != nil {
		t.Fatalf("POST %s: %v", method, err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("%s status = %d, want 200", method, resp.StatusCode)
	}
	var out mcpResponse
	if err := json.NewDecoder(resp.Body).Decode(&out); err != nil {
		t.Fatalf("decode %s response: %v", method, err)
	}
	if out.Error != nil {
		t.Fatalf("%s returned rpc error: %+v", method, out.Error)
	}
	return out
}

func TestMCPInitializeToolsListAndHotReloadLifecycle(t *testing.T) {
	srcDir := t.TempDir()
	cacheDir := filepath.Join(t.TempDir(), "mcp-kernel-cache")
	v1Path := writeTestKernelSource(t, srcDir, "kernel_v1.go", "same:", 10.0)
	v2Path := writeTestKernelSource(t, srcDir, "kernel_v2.go", "same:", 2.5)
	badPath := writeTestKernelSource(t, srcDir, "kernel_bad.go", "bad:", 1.0)

	eng := testHotReloadEngine(t, false)
	r := NewRunner(eng, Hooks{})
	r.RegisterLoader(PlaneDecoding, NewSourceKernelReloader(SourceKernelOptions{CacheDir: cacheDir}))

	srv := httptest.NewServer(NewHTTPHandler(r))
	defer srv.Close()
	client := srv.Client()

	t.Run("initialize", func(t *testing.T) {
		resp := postMCP(t, client, srv.URL, 1, "initialize", map[string]any{
			"protocolVersion": "2024-11-05",
			"capabilities":    map[string]any{},
			"clientInfo":      map[string]any{"name": "test-client", "version": "0.0.1"},
		})
		resBytes, err := json.Marshal(resp.Result)
		if err != nil {
			t.Fatalf("marshal result: %v", err)
		}
		var initRes struct {
			ProtocolVersion string         `json:"protocolVersion"`
			Capabilities    map[string]any `json:"capabilities"`
			ServerInfo      struct {
				Name    string `json:"name"`
				Version string `json:"version"`
			} `json:"serverInfo"`
		}
		if err := json.Unmarshal(resBytes, &initRes); err != nil {
			t.Fatalf("decode initialize result: %v", err)
		}
		if initRes.ProtocolVersion != "2024-11-05" {
			t.Fatalf("protocolVersion = %q, want 2024-11-05", initRes.ProtocolVersion)
		}
		if _, ok := initRes.Capabilities["tools"]; !ok {
			t.Fatalf("missing tools capability: %+v", initRes.Capabilities)
		}
		if initRes.ServerInfo.Name != "fak-enginekit" || initRes.ServerInfo.Version != ContractVersion {
			t.Fatalf("unexpected serverInfo: %+v", initRes.ServerInfo)
		}
	})

	t.Run("tools_list", func(t *testing.T) {
		resp := postMCP(t, client, srv.URL, 2, "tools/list", nil)
		resBytes, err := json.Marshal(resp.Result)
		if err != nil {
			t.Fatalf("marshal result: %v", err)
		}
		rawStr := string(resBytes)
		if strings.Contains(rawStr, "$schema") || strings.Contains(rawStr, "additionalProperties") {
			t.Fatalf("schema contains forbidden fields: %s", rawStr)
		}
		var listRes struct {
			Tools []mcpToolDefinition `json:"tools"`
		}
		if err := json.Unmarshal(resBytes, &listRes); err != nil {
			t.Fatalf("decode tools/list: %v", err)
		}
		if len(listRes.Tools) != 9 {
			t.Fatalf("tools count = %d, want 9", len(listRes.Tools))
		}
		byName := make(map[string]mcpToolDefinition, len(listRes.Tools))
		for _, tool := range listRes.Tools {
			byName[tool.Name] = tool
			if _, ok := tool.InputSchema["properties"]; !ok {
				t.Fatalf("tool %s missing properties", tool.Name)
			}
			if _, ok := tool.InputSchema["required"]; !ok {
				t.Fatalf("tool %s missing required", tool.Name)
			}
		}
		for _, name := range []string{
			"engine_components",
			"engine_reload",
			"engine_reload_batch",
			"engine_rollback",
			"engine_spec",
			"engine_telemetry",
			"engine_metrics",
			"engine_policy_apply",
			"engine_policy_revert",
		} {
			if _, ok := byName[name]; !ok {
				t.Fatalf("missing tool %s", name)
			}
		}
	})

	t.Run("tools_call_reload_components_and_rollback", func(t *testing.T) {
		callTool := func(id int, name string, args map[string]any) mcpToolResult {
			t.Helper()
			resp := postMCP(t, client, srv.URL, id, "tools/call", map[string]any{
				"name":      name,
				"arguments": args,
			})
			raw, err := json.Marshal(resp.Result)
			if err != nil {
				t.Fatalf("marshal tool result: %v", err)
			}
			var out mcpToolResult
			if err := json.Unmarshal(raw, &out); err != nil {
				t.Fatalf("unmarshal tool result: %v", err)
			}
			if len(out.Content) != 1 || out.Content[0].Type != "text" || out.Content[0].Text == "" {
				t.Fatalf("unexpected tool content: %+v", out.Content)
			}
			return out
		}

		resV1 := callTool(3, "engine_reload", map[string]any{
			"component_id": "decode-v1",
			"plane":        string(PlaneDecoding),
			"source_path":  v1Path,
		})
		if resV1.IsError {
			t.Fatalf("v1 reload returned isError=true: %s", resV1.Content[0].Text)
		}
		var recV1 HotReloadReceipt
		if err := json.Unmarshal([]byte(resV1.Content[0].Text), &recV1); err != nil {
			t.Fatalf("decode v1 receipt: %v", err)
		}
		if recV1.Status != HotReloadApplied || recV1.Generation != 2 || recV1.ArtifactDigest == "" {
			t.Fatalf("unexpected v1 receipt: %+v", recV1)
		}

		resV2 := callTool(4, "engine_reload", map[string]any{
			"component_id":   "decode-v1",
			"plane":          string(PlaneDecoding),
			"source_path":    v2Path,
			"require_parity": true,
		})
		if resV2.IsError {
			t.Fatalf("v2 reload returned isError=true: %s", resV2.Content[0].Text)
		}
		var recV2 HotReloadReceipt
		if err := json.Unmarshal([]byte(resV2.Content[0].Text), &recV2); err != nil {
			t.Fatalf("decode v2 receipt: %v", err)
		}
		if recV2.Status != HotReloadApplied || recV2.Generation != 3 || !recV2.Parity.Passed || recV2.Delta.Verdict != VerdictImproved {
			t.Fatalf("unexpected v2 receipt: %+v", recV2)
		}

		resBad := callTool(5, "engine_reload", map[string]any{
			"component_id":   "decode-v1",
			"plane":          string(PlaneDecoding),
			"source_path":    badPath,
			"require_parity": true,
		})
		if !resBad.IsError {
			t.Fatalf("expected parity rejection to set isError=true: %s", resBad.Content[0].Text)
		}
		var recBad HotReloadReceipt
		if err := json.Unmarshal([]byte(resBad.Content[0].Text), &recBad); err != nil {
			t.Fatalf("decode bad receipt: %v", err)
		}
		if recBad.Status != HotReloadRejected {
			t.Fatalf("status = %q, want %q", recBad.Status, HotReloadRejected)
		}

		resComps := callTool(6, "engine_components", map[string]any{})
		if resComps.IsError {
			t.Fatalf("engine_components failed: %s", resComps.Content[0].Text)
		}
		var inv ComponentInventory
		if err := json.Unmarshal([]byte(resComps.Content[0].Text), &inv); err != nil {
			t.Fatalf("decode inventory: %v", err)
		}
		if inv.Generation != 3 || len(inv.Components) == 0 || len(inv.History) != 2 {
			t.Fatalf("unexpected inventory: %+v", inv)
		}

		resRB := callTool(7, "engine_rollback", map[string]any{"generation": 1})
		if resRB.IsError {
			t.Fatalf("engine_rollback failed: %s", resRB.Content[0].Text)
		}
		var recRB HotReloadReceipt
		if err := json.Unmarshal([]byte(resRB.Content[0].Text), &recRB); err != nil {
			t.Fatalf("decode rollback receipt: %v", err)
		}
		if recRB.Status != HotReloadRolledBack || recRB.Generation != 1 || recRB.RollbackGeneration != 1 {
			t.Fatalf("unexpected rollback receipt: %+v", recRB)
		}

		resCompsAfter := callTool(8, "engine_components", map[string]any{})
		var invAfter ComponentInventory
		if err := json.Unmarshal([]byte(resCompsAfter.Content[0].Text), &invAfter); err != nil {
			t.Fatalf("decode inventory after rollback: %v", err)
		}
		if invAfter.Generation != 1 {
			t.Fatalf("generation after rollback = %d, want 1", invAfter.Generation)
		}

		resInvalidRB := callTool(9, "engine_rollback", map[string]any{"generation": 99})
		if !resInvalidRB.IsError {
			t.Fatalf("expected invalid rollback to set isError=true: %s", resInvalidRB.Content[0].Text)
		}

		resBatch := callTool(10, "engine_reload_batch", map[string]any{
			"candidates": []map[string]any{
				{
					"component_id":   "decode-v1",
					"plane":          string(PlaneDecoding),
					"source_path":    v2Path,
					"require_parity": true,
				},
				{
					"component_id":   "decode-v1",
					"plane":          string(PlaneDecoding),
					"source_path":    badPath,
					"require_parity": true,
				},
			},
			"continue_on_error": true,
			"select_best":       true,
		})
		if resBatch.IsError {
			t.Fatalf("engine_reload_batch returned error: %s", resBatch.Content[0].Text)
		}
		var batchReport HotReloadBatchReport
		if err := json.Unmarshal([]byte(resBatch.Content[0].Text), &batchReport); err != nil {
			t.Fatalf("decode batch report: %v", err)
		}
		if len(batchReport.Results) != 2 {
			t.Fatalf("len(Results) = %d, want 2", len(batchReport.Results))
		}

		resSpec := callTool(11, "engine_spec", map[string]any{})
		if resSpec.IsError {
			t.Fatalf("engine_spec returned error: %s", resSpec.Content[0].Text)
		}
		var specPayload struct {
			SpecDigest string `json:"spec_digest"`
			Generation int    `json:"generation"`
		}
		if err := json.Unmarshal([]byte(resSpec.Content[0].Text), &specPayload); err != nil {
			t.Fatalf("decode engine_spec: %v", err)
		}
		if specPayload.SpecDigest == "" || specPayload.Generation == 0 {
			t.Fatalf("unexpected engine_spec payload: %+v", specPayload)
		}

		resTelemetry := callTool(12, "engine_telemetry", map[string]any{})
		if resTelemetry.IsError {
			t.Fatalf("engine_telemetry returned error: %s", resTelemetry.Content[0].Text)
		}
		var telPayload struct {
			EngineID string `json:"engine_id"`
		}
		if err := json.Unmarshal([]byte(resTelemetry.Content[0].Text), &telPayload); err != nil {
			t.Fatalf("decode engine_telemetry: %v", err)
		}
		if telPayload.EngineID != eng.Spec().ID {
			t.Fatalf("engine_id = %q, want %q", telPayload.EngineID, eng.Spec().ID)
		}

		resMetrics := callTool(13, "engine_metrics", map[string]any{})
		if resMetrics.IsError {
			t.Fatalf("engine_metrics returned error: %s", resMetrics.Content[0].Text)
		}

		resPolicyApply := callTool(14, "engine_policy_apply", map[string]any{
			"version":    "v1",
			"hypothesis": "mcp-test",
			"control_overrides": map[string]any{
				"batch_size":      2,
				"draft_depth":     1,
				"kv_tier":         "fp16",
				"max_concurrency": 2,
			},
		})
		if resPolicyApply.IsError {
			t.Fatalf("engine_policy_apply returned error: %s", resPolicyApply.Content[0].Text)
		}
		var applyTr PolicyTransition
		if err := json.Unmarshal([]byte(resPolicyApply.Content[0].Text), &applyTr); err != nil {
			t.Fatalf("decode policy apply: %v", err)
		}
		if applyTr.Action != "apply" || applyTr.HistoryDepth != 1 {
			t.Fatalf("unexpected apply transition: %+v", applyTr)
		}

		resPolicyRevert := callTool(15, "engine_policy_revert", map[string]any{})
		if resPolicyRevert.IsError {
			t.Fatalf("engine_policy_revert returned error: %s", resPolicyRevert.Content[0].Text)
		}
		var revertTr PolicyTransition
		if err := json.Unmarshal([]byte(resPolicyRevert.Content[0].Text), &revertTr); err != nil {
			t.Fatalf("decode policy revert: %v", err)
		}
		if revertTr.Action != "revert" || revertTr.HistoryDepth != 0 {
			t.Fatalf("unexpected revert transition: %+v", revertTr)
		}

		resEmptyRevert := callTool(16, "engine_policy_revert", map[string]any{})
		if !resEmptyRevert.IsError {
			t.Fatalf("expected empty policy revert to set isError=true")
		}
	})
}
