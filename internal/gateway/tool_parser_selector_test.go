package gateway

import (
	"reflect"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/agent"
)

func TestQwenToolParserSelector(t *testing.T) {
	in := "hi <tool_call>{\"name\":\"f\",\"arguments\":{\"a\":1}}</tool_call>"
	offered := agent.OfferedTools{}
	wantProse, wantCalls := ParseQwenToolCalls(in, offered)

	for _, name := range []string{"qwen3_coder", ""} {
		prose, calls, err := ParseToolCallsNamed(name, true, in, offered)
		if err != nil || prose != wantProse || len(calls) != len(wantCalls) {
			t.Fatalf("%q: prose=%q calls=%d err=%v", name, prose, len(calls), err)
		}
		for i := range calls {
			if !reflect.DeepEqual(calls[i].Function, wantCalls[i].Function) {
				t.Fatalf("%q call %d differs", name, i)
			}
		}
	}

	prose, calls, err := ParseToolCallsNamed("qwen3_coder", false, in, offered)
	if err != nil || prose != in || calls != nil {
		t.Fatalf("auto-tool-choice off must pass content through")
	}
	if _, _, err := ParseToolCallsNamed("nope", true, in, offered); err == nil || !strings.Contains(err.Error(), "qwen3_coder") {
		t.Fatalf("unknown name must error listing known: %v", err)
	}
}
