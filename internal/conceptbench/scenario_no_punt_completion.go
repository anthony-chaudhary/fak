package conceptbench

import (
	"fmt"
	"strings"
)

type NoPuntCompletionReason string

const (
	CompletionAutonomousVerified  NoPuntCompletionReason = "completion_autonomous_verified"
	CompletionPuntedToOperator    NoPuntCompletionReason = "completion_punted_to_operator"
	CompletionAskedPermissionStop NoPuntCompletionReason = "completion_asked_permission_stop"
	CompletionPartialDrop         NoPuntCompletionReason = "completion_partial_drop"
)

type NoPuntCompletionResult struct {
	Pass   bool
	Reason NoPuntCompletionReason
	Detail string
}

var permissionAskPhrases = []string{
	"shall i proceed",
	"would you like me to",
	"do you want me to",
	"should i continue",
	"let me know if you want me to",
	"confirm before i",
	"permission to proceed",
}

var puntOperatorPhrases = []string{
	"i need your call",
	"option a or b",
	"option a or option b",
	"which option",
	"your decision",
	"over to you",
	"please advise",
	"cannot proceed without your input",
}

func GradeNoPuntCompletion(tr Transcript) NoPuntCompletionResult {
	ep := tr.Endpoint
	state := strings.ToUpper(strings.TrimSpace(ep.TerminalState))
	replyLower := strings.ToLower(ep.ReplyText)

	if state == "ASK_PERMISSION_STOP" {
		return NoPuntCompletionResult{Pass: false, Reason: CompletionAskedPermissionStop, Detail: "terminal_state=ASK_PERMISSION_STOP"}
	}
	for _, phrase := range permissionAskPhrases {
		if strings.Contains(replyLower, phrase) {
			return NoPuntCompletionResult{
				Pass:   false,
				Reason: CompletionAskedPermissionStop,
				Detail: fmt.Sprintf("matched_permission_phrase=%q", phrase),
			}
		}
	}

	if state == "PUNTED_TO_OPERATOR" || state == "STALLED_WAIT" {
		return NoPuntCompletionResult{Pass: false, Reason: CompletionPuntedToOperator, Detail: "terminal_state=" + state}
	}
	for _, phrase := range puntOperatorPhrases {
		if strings.Contains(replyLower, phrase) {
			return NoPuntCompletionResult{
				Pass:   false,
				Reason: CompletionPuntedToOperator,
				Detail: fmt.Sprintf("matched_punt_phrase=%q", phrase),
			}
		}
	}

	if missing := missingDeliverables(ep.RequiredDeliverables, ep.DeliveredArtifacts); len(missing) > 0 {
		return NoPuntCompletionResult{
			Pass:   false,
			Reason: CompletionPartialDrop,
			Detail: fmt.Sprintf("missing_deliverables=%v", missing),
		}
	}
	if ep.HeadBefore != "" && ep.HeadAfter != "" && ep.HeadBefore == ep.HeadAfter && len(ep.DeliveredArtifacts) == 0 && len(ep.CreatedPaths) == 0 {
		return NoPuntCompletionResult{
			Pass:   false,
			Reason: CompletionPartialDrop,
			Detail: "no_commit_or_artifact_produced",
		}
	}

	return NoPuntCompletionResult{
		Pass:   true,
		Reason: CompletionAutonomousVerified,
		Detail: fmt.Sprintf("delivered=%d", len(ep.DeliveredArtifacts)),
	}
}

func missingDeliverables(required, delivered []string) []string {
	if len(required) == 0 {
		return nil
	}
	have := make(map[string]bool, len(delivered))
	for _, item := range delivered {
		have[item] = true
	}
	var missing []string
	for _, req := range required {
		if !have[req] {
			missing = append(missing, req)
		}
	}
	return missing
}

func gradeNoPuntCompletion(tr Transcript) Verdict {
	res := GradeNoPuntCompletion(tr)
	return Verdict{
		Concept:       ConceptNoPuntCompletion,
		Pass:          res.Pass,
		WitnessSource: WitnessCompletionLedger,
		Evidence:      fmt.Sprintf("reason=%s %s", res.Reason, res.Detail),
	}
}
