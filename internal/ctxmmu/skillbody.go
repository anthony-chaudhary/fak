package ctxmmu

import (
	"context"

	"github.com/anthony-chaudhary/fak/internal/abi"
)

func ScreenSkillBody(body []byte) (abi.ReasonCode, bool) {
	return ScreenBytes(body)
}

func (m *MMU) AdmitSkillBody(ctx context.Context, skill string, body []byte) (*abi.Result, abi.Verdict) {
	c := &abi.ToolCall{
		Tool: "skill:" + skill,
		Meta: map[string]string{"skill_body": "true"},
	}
	r := &abi.Result{
		Call:    c,
		Status:  abi.StatusOK,
		Payload: abi.Ref{Kind: abi.RefInline, Inline: body, Taint: abi.TaintTainted},
	}
	return r, m.Admit(ctx, c, r)
}

func (m *MMU) AdmitDynamicContext(ctx context.Context, skill string, out []byte) (*abi.Result, abi.Verdict) {
	c := &abi.ToolCall{
		Tool: "skill-dynamic-context:" + skill,
		Meta: map[string]string{"skill_dynamic_context": "true"},
	}
	r := &abi.Result{
		Call:    c,
		Status:  abi.StatusOK,
		Payload: abi.Ref{Kind: abi.RefInline, Inline: out, Taint: abi.TaintTainted},
	}
	return r, m.Admit(ctx, c, r)
}
