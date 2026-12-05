package gateway

import (
	"encoding/json"
	"strings"
)

func reversibilityGateNote(a ToolAdjudication) string {
	if a.Verdict.Kind != "REQUIRE_WITNESS" || a.Verdict.By != "monitor/reversibility" {
		return ""
	}
	var env struct {
		Class        string `json:"class"`
		Preview      string `json:"preview"`
		ConfirmToken string `json:"confirm_token"`
	}
	if err := json.Unmarshal([]byte(a.Verdict.Detail["claim"]), &env); err != nil || env.ConfirmToken == "" {
		return ""
	}
	var b strings.Builder
	b.WriteString("preview-confirm gate: ")
	if env.Preview != "" {
		b.WriteString(env.Preview)
	} else {
		b.WriteString(env.Class)
	}
	b.WriteString(`. If this call is deliberate, re-propose it byte-identical — same tool and same command text; the free-text description need not match, but any change to the command issues a different token — with "_fak_confirm":"`)
	b.WriteString(env.ConfirmToken)
	b.WriteString(`" added to the tool input (the kernel verifies and strips the key before dispatch, so the tool never sees it).`)
	return b.String()
}

func reasonOrKind(v WireVerdict) string {
	if v.Reason != "" {
		return v.Reason
	}
	return v.Kind
}

func remedyNote(a ToolAdjudication) string {
	remedy := a.Verdict.Detail["remedy"]
	if remedy == "" {
		return ""
	}
	return "sanctioned alternative: " + remedy
}
