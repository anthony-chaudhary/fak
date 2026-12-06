package agent

import (
	"context"
	"encoding/json"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/abi"
	"github.com/anthony-chaudhary/fak/internal/adjudicator"
	"github.com/anthony-chaudhary/fak/internal/kernel"
	"github.com/anthony-chaudhary/fak/internal/refutil"
)

func TestSessionToolsArmDisarm(t *testing.T) {
	DisarmSessionTools()
	if cat := SessionToolCatalog(); cat != nil {
		t.Fatalf("expected nil catalog when unarmed, got %v", cat)
	}
	if allow := sessionToolAllow(); allow != nil {
		t.Fatalf("expected nil allow when unarmed, got %v", allow)
	}
	if _, ok := sessionToolMeta(ToolAgentInspect); ok {
		t.Fatalf("expected sessionToolMeta ok=false when unarmed")
	}

	gate := sessionToolGate{}
	if v := gate.Adjudicate(context.Background(), &abi.ToolCall{Tool: ToolAgentInspect}); v.Kind != abi.VerdictDefer {
		t.Fatalf("expected VerdictDefer when unarmed, got %v", v.Kind)
	}

	cat, err := ArmSessionTools()
	if err != nil {
		t.Fatalf("ArmSessionTools: %v", err)
	}
	t.Cleanup(DisarmSessionTools)

	if len(cat) != 2 || cat[0].Function.Name != ToolAgentInspect || cat[1].Function.Name != ToolAgentStatus {
		t.Fatalf("unexpected catalog: %+v", cat)
	}
	allow := sessionToolAllow()
	if len(allow) != 2 || allow[0] != ToolAgentInspect || allow[1] != ToolAgentStatus {
		t.Fatalf("unexpected allow: %v", allow)
	}
	meta, ok := sessionToolMeta(ToolAgentInspect)
	if !ok || meta["readOnlyHint"] != "true" {
		t.Fatalf("unexpected meta: %v (ok=%v)", meta, ok)
	}

	tc := &abi.ToolCall{Tool: ToolAgentInspect}
	v := gate.Adjudicate(context.Background(), tc)
	if v.Kind != abi.VerdictAllow || v.By != RungNameSession || tc.Engine != EngineSession {
		t.Fatalf("gate = (%v, %q, engine=%q)", v.Kind, v.By, tc.Engine)
	}
}

func TestSessionToolsSyscall(t *testing.T) {
	reg := NewSkillRegistry()
	reg.Register(&Skill{Name: "alpha", Description: "Alpha skill"})
	reg.Register(&Skill{Name: "beta", Description: "Beta skill"})

	prevHook := sessionInspectToolsHook
	sessionInspectToolsHook = func(context.Context) map[string]any {
		return map[string]any{"surface_mode": "progressive"}
	}

	root := t.TempDir()
	ArmSkills(reg)
	_, _ = ArmMemoryTools(root, "")
	_, _ = ArmTodoTools()
	if _, err := ArmSessionTools(); err != nil {
		t.Fatalf("ArmSessionTools: %v", err)
	}

	t.Cleanup(func() {
		sessionInspectToolsHook = prevHook
		DisarmSkills()
		DisarmMemoryTools()
		DisarmTodoTools()
		DisarmSessionTools()
		SetConfiguredPosture(adjudicator.PostureDefaultOpen)
		Configure()
	})

	SetConfiguredPosture(adjudicator.PostureDefaultOpen)
	Configure()

	ctx := context.Background()
	k := kernel.New("localtools")

	callInspect := func(argsJSON string) (*abi.Result, abi.Verdict, map[string]any) {
		t.Helper()
		tc := &abi.ToolCall{Tool: ToolAgentInspect, Args: putBytes(ctx, []byte(argsJSON))}
		res, verdict := k.Syscall(ctx, tc)
		body := refutil.Bytes(ctx, res.Payload)
		var out map[string]any
		if err := json.Unmarshal(body, &out); err != nil {
			t.Fatalf("unmarshal output (%s): %v", string(body), err)
		}
		return res, verdict, out
	}

	resAll, vAll, outAll := callInspect(`{"section":"all"}`)
	if vAll.Kind != abi.VerdictAllow || vAll.By != RungNameSession || resAll.Status != abi.StatusOK {
		t.Fatalf("agent_inspect(all) failed: verdict=%v status=%v out=%v", vAll.Kind, resAll.Status, outAll)
	}
	toolsSec, ok := outAll["tools"].(map[string]any)
	if !ok {
		t.Fatalf("missing tools section: %v", outAll)
	}
	if int(toolsSec["active_skills_count"].(float64)) != 2 {
		t.Fatalf("active_skills_count = %v, want 2", toolsSec["active_skills_count"])
	}
	surf, ok := toolsSec["progressive_surface"].(map[string]any)
	if !ok || surf["surface_mode"] != "progressive" {
		t.Fatalf("unexpected progressive_surface: %v", toolsSec["progressive_surface"])
	}
	if _, ok := outAll["goal"].(map[string]any); !ok {
		t.Fatalf("missing goal section")
	}
	if _, ok := outAll["budget"].(map[string]any); !ok {
		t.Fatalf("missing budget section")
	}
	memSec, ok := outAll["memory"].(map[string]any)
	if !ok || memSec["armed"] != true {
		t.Fatalf("unexpected memory section: %v", outAll["memory"])
	}

	resTools, _, outTools := callInspect(`{"section":"tools"}`)
	if resTools.Status != abi.StatusOK {
		t.Fatalf("agent_inspect(tools) status = %v", resTools.Status)
	}
	if _, exists := outTools["memory"]; exists {
		t.Fatalf("expected memory section omitted when section=tools")
	}

	resBad, _, _ := callInspect(`{"section":"unknown"}`)
	if resBad.Status != abi.StatusError {
		t.Fatalf("expected error status for invalid section, got %v", resBad.Status)
	}
}
