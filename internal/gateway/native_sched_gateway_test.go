package gateway

import (
	"context"
	"encoding/json"
	"reflect"
	"sync"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/abi"
	"github.com/anthony-chaudhary/fak/internal/model"
	"github.com/anthony-chaudhary/fak/internal/modelengine"
)

func TestGatewayDrivesContinuousBatchingScheduler(t *testing.T) {
	abi.ResetForTest()
	abi.RegisterRegionBackend(inlineBackend{})
	registerTestAdjudicator(t, 0, toolAdj{}) // allow* dispatch to the engine, deny* refuse

	m := model.NewSynthetic(modelengine.SyntheticConfig())
	sched := modelengine.NewNativeScheduler(m)
	t.Cleanup(sched.Close) // stop the run loop; idempotent, lanes already drained
	ref := modelengine.New()
	ref.Preload(m) // same weights, no lazy synthetic build

	abi.RegisterEngine("native-sched", sched)
	abi.RegisterEngine("inkernel-ref", ref)

	srvSched, err := New(Config{EngineID: "native-sched", Model: "m", VDSO: true})
	if err != nil {
		t.Fatalf("New(scheduler gateway): %v", err)
	}
	t.Cleanup(srvSched.Close)
	srvRef, err := New(Config{EngineID: "inkernel-ref", Model: "m", VDSO: true})
	if err != nil {
		t.Fatalf("New(reference gateway): %v", err)
	}
	t.Cleanup(srvRef.Close)

	calls := []struct{ tool, args string }{
		{"allow_search", `{"q":"flights SFO"}`},
		{"allow_lookup", `{"id":42}`},
		{"allow_list", `{"region":"EU"}`},
	}

	refTokens := make([][]int, len(calls))
	for i, c := range calls {
		_, env, err := srvRef.syscall(context.Background(), c.tool, c.args, false, "", "")
		if err != nil {
			t.Fatalf("reference syscall %q: %v", c.tool, err)
		}
		refTokens[i] = decodeGatewayGeneratedTokens(t, env)
	}

	schedTokens := make([][]int, len(calls))
	errs := make([]error, len(calls))
	var wg sync.WaitGroup
	for i, c := range calls {
		wg.Add(1)
		go func(i int, tool, args string) {
			defer wg.Done()
			_, env, e := srvSched.syscall(context.Background(), tool, args, false, "", "")
			if e != nil {
				errs[i] = e
				return
			}
			schedTokens[i] = decodeGatewayGeneratedTokensConc(env)
		}(i, c.tool, c.args)
	}
	wg.Wait()

	for i, c := range calls {
		if errs[i] != nil {
			t.Fatalf("scheduler syscall %q: %v", c.tool, errs[i])
		}
		if len(schedTokens[i]) == 0 {
			t.Fatalf("scheduler call %q returned no generated tokens", c.tool)
		}
		if !reflect.DeepEqual(schedTokens[i], refTokens[i]) {
			t.Fatalf("call %q: scheduler tokens %v != per-request reference %v",
				c.tool, schedTokens[i], refTokens[i])
		}
	}
}

func decodeGatewayGeneratedTokens(t *testing.T, env *ResultEnvelope) []int {
	t.Helper()
	if env == nil {
		t.Fatal("nil result envelope from gateway syscall")
	}
	if env.Status != statusName(abi.StatusOK) {
		t.Fatalf("result status = %q, want OK (payload %q)", env.Status, env.Content)
	}
	var p struct {
		Engine string `json:"engine"`
		Tokens []int  `json:"generated_tokens"`
	}
	if err := json.Unmarshal([]byte(env.Content), &p); err != nil {
		t.Fatalf("decode in-kernel payload %q: %v", env.Content, err)
	}
	if p.Engine != modelengine.EngineID {
		t.Fatalf("payload engine = %q, want %q (a real in-kernel decode, not a mock)",
			p.Engine, modelengine.EngineID)
	}
	if len(p.Tokens) == 0 {
		t.Fatalf("in-kernel payload carried no generated tokens: %q", env.Content)
	}
	return p.Tokens
}

func decodeGatewayGeneratedTokensConc(env *ResultEnvelope) []int {
	if env == nil || env.Status != statusName(abi.StatusOK) {
		return nil
	}
	var p struct {
		Engine string `json:"engine"`
		Tokens []int  `json:"generated_tokens"`
	}
	if err := json.Unmarshal([]byte(env.Content), &p); err != nil || p.Engine != modelengine.EngineID {
		return nil
	}
	return p.Tokens
}
