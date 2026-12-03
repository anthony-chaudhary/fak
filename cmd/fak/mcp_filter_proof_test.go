package main

import (
	"bytes"
	"encoding/json"
	"path/filepath"
	"reflect"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/gateway"
)

func TestMCPFilterProofCommand(t *testing.T) {
	var out, errw bytes.Buffer
	if code := runMCPFilterProof(&out, &errw, []string{"--json"}); code != 0 {
		t.Fatalf("code=%d err=%s", code, errw.String())
	}
	var got struct {
		Verdict               string  `json:"verdict"`
		TaskSuccessRate       float64 `json:"task_success_rate"`
		SearchRecall          float64 `json:"search_recall"`
		FirstCallRouteSuccess float64 `json:"first_call_route_success"`
		Active                struct {
			SavedBytes int `json:"saved_bytes"`
		} `json:"active"`
	}
	if err := json.Unmarshal(out.Bytes(), &got); err != nil {
		t.Fatal(err)
	}
	if got.Verdict != "PASS" || got.TaskSuccessRate != 1 || got.SearchRecall != 1 || got.FirstCallRouteSuccess != 1 || got.Active.SavedBytes <= 0 {
		t.Fatalf("proof=%+v", got)
	}
}

func TestMCPFilterProofStatusAllowlistParity(t *testing.T) {
	cfgPath := filepath.Join(t.TempDir(), "mcp.json")
	var statusOut, statusErr bytes.Buffer
	if code := runMCPStatus(&statusOut, &statusErr, []string{"--client", "project", "--path", cfgPath, "--json"}); code != 0 {
		t.Fatalf("mcp status code=%d err=%s", code, statusErr.String())
	}
	var proofOut, proofErr bytes.Buffer
	if code := runMCPFilterProof(&proofOut, &proofErr, []string{"--json"}); code != 0 {
		t.Fatalf("mcp-filter-proof code=%d err=%s", code, proofErr.String())
	}

	var statusDoc struct {
		ToolFilter struct {
			Status    gateway.MCPToolFilterStatus `json:"status"`
			Allowlist []string                    `json:"allowlist"`
		} `json:"tool_filter"`
	}
	if err := json.Unmarshal(statusOut.Bytes(), &statusDoc); err != nil {
		t.Fatalf("decode status: %v\n%s", err, statusOut.String())
	}
	var proofDoc gateway.NativeMCPFilterProof
	if err := json.Unmarshal(proofOut.Bytes(), &proofDoc); err != nil {
		t.Fatalf("decode proof: %v\n%s", err, proofOut.String())
	}

	if statusDoc.ToolFilter.Status != proofDoc.Active {
		t.Fatalf("CLI mcp status tool_filter=%+v != mcp_filter_proof active=%+v", statusDoc.ToolFilter.Status, proofDoc.Active)
	}
	if len(statusDoc.ToolFilter.Allowlist) != proofDoc.Active.ToolsAfter || len(statusDoc.ToolFilter.Allowlist) == 0 {
		t.Fatalf("allowlist len=%d, want %d (>0)", len(statusDoc.ToolFilter.Allowlist), proofDoc.Active.ToolsAfter)
	}
	view, err := currentMCPToolFilterView()
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(statusDoc.ToolFilter.Allowlist, view.Allowlist) {
		t.Fatalf("allowlist discrepancy: status=%v vs view=%v", statusDoc.ToolFilter.Allowlist, view.Allowlist)
	}
}
