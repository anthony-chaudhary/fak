package agent

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"strings"

	"github.com/anthony-chaudhary/fak/internal/attemptbudget"
)

// errRepeatedFailureFinish ends a finish-protocol run after the identical-failure guard
// tripped twice. run turns it into the synthesized final answer, not an error exit.
var errRepeatedFailureFinish = errors.New("REPEATED_IDENTICAL_TOOL_FAILURE: run ended after a second identical failure")

// noteRepeatedFailureTrip handles one identical-failure trip on the finish-protocol path.
// The first trip queues a directive for the next model request and restarts the count, so
// the model gets one redirected attempt. A second trip reports true: the run must end.
func (r *armRunner) noteRepeatedFailureTrip(tool, content string) bool {
	r.repeatedFailureTrips++
	r.repeatedFailures = attemptbudget.RepeatedFailureTracker{}
	if r.repeatedFailureTrips > 1 {
		return true
	}
	r.repeatedFailureTool = tool
	r.repeatedFailureNudge = repeatedFailureDirective(tool, content)
	return false
}

// repeatedFailureDirective is the one-time redirect after the first identical-failure trip.
// It names the failing call's error and asks for a changed approach or an explicit blocker.
func repeatedFailureDirective(tool, content string) string {
	return fmt.Sprintf("The identical %s call failed repeatedly (last error: %s). Read the target again and change your approach, or report the blocker in the final answer. Do not repeat the same call.", tool, snippet(content))
}

// canonicalFailureKey identifies semantically identical failed tool calls. It
// returns no key for successful, skipped, malformed, or otherwise unrecognized
// tool results.
func canonicalFailureKey(tool, rawArgs, content string) (key string, failed bool) {
	var receipt ToolReceipt
	if err := json.Unmarshal([]byte(content), &receipt); err == nil && receipt.Status == ToolResultError {
		normalized, err := json.Marshal(receipt)
		if err != nil {
			return "", false
		}
		return joinFailureKey(tool, canonicalArgs(rawArgs), string(normalized)), true
	}

	var result map[string]any
	if err := json.Unmarshal([]byte(content), &result); err != nil {
		return "", false
	}
	errorText, ok := result["error"].(string)
	errorText = strings.TrimSpace(errorText)
	if !ok || errorText == "" {
		return "", false
	}
	return joinFailureKey(tool, canonicalArgs(rawArgs), errorText), true
}

func canonicalArgs(rawArgs string) string {
	var args any
	if err := json.Unmarshal([]byte(rawArgs), &args); err != nil {
		return strings.TrimSpace(rawArgs)
	}
	canonical, err := json.Marshal(args)
	if err != nil {
		return strings.TrimSpace(rawArgs)
	}
	return string(canonical)
}

func joinFailureKey(tool, args, normalizedError string) string {
	key, _ := json.Marshal([]string{tool, args, normalizedError})
	return string(key)
}

func recordRepeatedFailure(t *attemptbudget.RepeatedFailureTracker, tool, rawArgs, content string) bool {
	var rc ToolReceipt
	if json.Unmarshal([]byte(content), &rc) != nil || rc.Status != ToolResultError {
		return t.Record("", true)
	}
	var b bytes.Buffer
	if json.Compact(&b, []byte(rawArgs)) == nil {
		rawArgs = b.String()
	}
	key, _ := canonicalFailureKey(tool, rawArgs, content)
	return t.Record(key, false)
}
