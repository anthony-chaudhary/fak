package agent

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"reflect"
	"strings"
	"testing"
)

// fak-test:runtime fast est=1s
func TestResponsesCompactPreservesMiddleToolProtocol(t *testing.T) {
	t.Parallel()
	call := ToolCall{ID: "call_middle", Type: "function", Function: Func{Name: "read", Arguments: `{"path":"` + strings.Repeat("a", 2048) + `"}`}}
	for _, test := range []struct {
		name          string
		calls         []ToolCall
		goalResult    bool
		budgetAtSplit bool
		legacy        bool
		missingID     bool
		resultRole    string
	}{
		{name: "goal result", calls: []ToolCall{call}, goalResult: true},
		{name: "budget between call and result", calls: []ToolCall{call}, budgetAtSplit: true},
		{name: "parallel calls with goal result", calls: []ToolCall{call, {ID: "call_parallel", Type: "function", Function: Func{Name: "stat", Arguments: `{"path":"b"}`}}}, goalResult: true},
		{name: "legacy function exchange", calls: []ToolCall{call}, legacy: true},
		{name: "tool result without ID", calls: []ToolCall{call}, missingID: true},
		{name: "ID-bearing result", calls: []ToolCall{call}, resultRole: RoleAssistant},
	} {
		t.Run(test.name, func(t *testing.T) {
			t.Parallel()
			messages := []Message{
				{Role: RoleUser, Content: "Original task."},
				{Role: RoleAssistant, ToolCalls: test.calls},
			}
			if test.legacy {
				function := call.Function
				messages[1].ToolCalls = nil
				messages[1].FunctionCall = &function
			}
			for i, tc := range test.calls {
				content := "retained tool result"
				if test.goalResult && i == 0 {
					content = "Goal: retain this result"
				}
				result := Message{Role: RoleTool, ToolCallID: tc.ID, Name: tc.Function.Name, Content: content, ToolResultIsError: true, Witness: "version:1"}
				if test.legacy {
					result.Role, result.ToolCallID = "function", ""
				}
				if test.missingID {
					result.ToolCallID = ""
				}
				if test.resultRole != "" {
					result.Role = test.resultRole
				}
				messages = append(messages, result)
			}
			protocolEnd := len(messages)
			messages = append(messages,
				Message{Role: RoleAssistant, Content: strings.Repeat("ordinary middle context ", 200)},
				Message{Role: RoleAssistant, Content: "Recent assistant."},
				Message{Role: RoleUser, Content: "Recent user."},
			)
			budget := 1
			if test.budgetAtSplit {
				emptyDigest := sha256.Sum256(nil)
				stub := Message{Role: RoleAssistant, Content: "[fak:compacted id=" + hex.EncodeToString(emptyDigest[:]) + ` size=0 turns=1 hint="fak_context_restore"]`}
				budget = EstimateResponsesMessagesTokens(messages) - EstimateResponsesMessageTokens(messages[1]) + EstimateResponsesMessageTokens(stub)
			}
			original, err := json.Marshal(messages)
			if err != nil {
				t.Fatal(err)
			}
			var saved [][]byte
			compacted, outcome, err := CompactResponsesMessages(messages, budget, func(body []byte) string {
				saved = append(saved, append([]byte(nil), body...))
				digest := sha256.Sum256(body)
				return hex.EncodeToString(digest[:])
			})
			if err != nil {
				t.Fatal(err)
			}
			if test.budgetAtSplit {
				// Paired tool-call + tool-result span compacts atomically into a single turns=2 stub
				// (never splitting the call from its result) and brings the request within budget.
				if len(compacted) != len(messages)-1 {
					t.Fatalf("paired tool span compaction len=%d, want %d", len(compacted), len(messages)-1)
				}
				ref, _, turns, ok := ParseResponsesCompactStub(compacted[1].Content)
				if !ok || ref == "" || turns != 2 {
					t.Fatalf("expected atomic turns=2 stub at index 1, got %q (turns=%d ok=%v)", compacted[1].Content, turns, ok)
				}
				for _, m := range compacted {
					if m.Role == RoleTool && m.ToolCallID == "call_middle" {
						t.Fatal("tool result was orphaned instead of compacted with its call")
					}
				}
				actualTokens := EstimateResponsesMessagesTokens(compacted)
				if actualTokens > budget {
					t.Errorf("actualTokens=%d exceeded budget=%d", actualTokens, budget)
				}
				if outcome.OriginalTokens != EstimateResponsesMessagesTokens(messages) || outcome.CompactedTokens != actualTokens || outcome.ShedTokens != outcome.OriginalTokens-actualTokens {
					t.Error("reported token accounting differs from retained messages")
				}
				return
			}
			if len(compacted) != len(messages) {
				t.Fatalf("compaction changed message count: got %d want %d", len(compacted), len(messages))
			}
			for i := 1; i < protocolEnd; i++ {
				if !reflect.DeepEqual(compacted[i], messages[i]) {
					t.Errorf("tool protocol message %d metadata changed (role=%q call_id=%q)", i, messages[i].Role, messages[i].ToolCallID)
				}
			}
			if outcome.ShedTurns == 0 || len(saved) == 0 || compacted[protocolEnd].Content == messages[protocolEnd].Content {
				t.Error("ordinary middle text was not compacted")
			}
			for _, body := range saved {
				if string(body) != messages[protocolEnd].Content {
					t.Errorf("content-only restore received non-plain payload (%d bytes)", len(body))
				}
			}
			if !reflect.DeepEqual(compacted[0], messages[0]) || !reflect.DeepEqual(compacted[len(compacted)-2:], messages[len(messages)-2:]) {
				t.Error("prefix or recent suffix changed")
			}
			after, err := json.Marshal(messages)
			if err != nil || string(after) != string(original) {
				t.Error("compaction mutated caller input")
			}
			actualTokens := EstimateResponsesMessagesTokens(compacted)
			if outcome.OriginalTokens != EstimateResponsesMessagesTokens(messages) || outcome.CompactedTokens != actualTokens || outcome.ShedTokens != outcome.OriginalTokens-actualTokens {
				t.Error("reported token accounting differs from retained messages")
			}
			if !test.budgetAtSplit && actualTokens <= budget {
				t.Error("protected protocol should retain explicit over-budget fallback")
			}
		})
	}
}

func TestResponsesCompact_PrefixAnchorPreserved(t *testing.T) {
	messages := []Message{
		{Role: RoleSystem, Content: "You are an autonomous agent system prompt with extensive developer guidelines."},
		{Role: "developer", Content: "Tools available: [Read, Edit, Write, Bash, ContextRestore]."},
		{Role: RoleUser, Content: "Initial user instruction: bootstrap the new service architecture."},
		{Role: RoleAssistant, Content: strings.Repeat("Detailed intermediate plan step 1: initialize components. ", 20)},
		{Role: RoleUser, Content: strings.Repeat("User feedback on step 1: looks good, continue with step 2. ", 20)},
		{Role: RoleAssistant, Content: strings.Repeat("Detailed intermediate plan step 2: wire dependencies. ", 20)},
		{Role: RoleUser, Content: strings.Repeat("User feedback on step 2: please proceed to testing. ", 20)},
		{Role: RoleAssistant, Content: "Recent assistant turn: preparing test suite execution."},
		{Role: RoleUser, Content: "Recent user turn: execute the tests now."},
	}

	origTokens := EstimateResponsesMessagesTokens(messages)
	budget := origTokens / 2 // force aggressive compaction

	compacted, outcome, err := CompactResponsesMessages(messages, budget, nil)
	if err != nil {
		t.Fatalf("CompactResponsesMessages returned error: %v", err)
	}

	if !outcome.PrefixAnchorPreserved {
		t.Fatalf("expected PrefixAnchorPreserved == true, got false")
	}

	if outcome.ShedTurns == 0 {
		t.Fatalf("expected middle turns to be shed, got ShedTurns == 0")
	}

	// Verify leading prefix anchor messages (0, 1, 2) are 100% untouched
	if len(compacted) < 3 {
		t.Fatalf("compacted messages length %d too short", len(compacted))
	}
	for i := 0; i <= 2; i++ {
		if compacted[i].Role != messages[i].Role {
			t.Errorf("prefix message %d role mutated: got %q, want %q", i, compacted[i].Role, messages[i].Role)
		}
		if compacted[i].Content != messages[i].Content {
			t.Errorf("prefix message %d content mutated: got %q, want %q", i, compacted[i].Content, messages[i].Content)
		}
	}
}

func TestResponsesCompact_MiddleTurnsShedToBudget(t *testing.T) {
	messages := []Message{
		{Role: RoleSystem, Content: "System prompt instructions for Responses wire."},
		{Role: RoleUser, Content: "First user message establishing the thread."},
		{Role: RoleAssistant, Content: strings.Repeat("Middle assistant turn A with considerable context length. ", 25)},
		{Role: RoleUser, Content: strings.Repeat("Middle user turn B with considerable context length. ", 25)},
		{Role: RoleAssistant, Content: strings.Repeat("Middle assistant turn C with considerable context length. ", 25)},
		{Role: RoleUser, Content: strings.Repeat("Middle user turn D with considerable context length. ", 25)},
		{Role: RoleAssistant, Content: "Recent suffix assistant turn."},
		{Role: RoleUser, Content: "Recent suffix user turn."},
	}

	origTokens := EstimateResponsesMessagesTokens(messages)
	budget := origTokens / 2

	compacted, outcome, err := CompactResponsesMessages(messages, budget, nil)
	if err != nil {
		t.Fatalf("CompactResponsesMessages returned error: %v", err)
	}

	if outcome.OriginalTokens != origTokens {
		t.Errorf("OriginalTokens = %d, want %d", outcome.OriginalTokens, origTokens)
	}

	if outcome.CompactedTokens > budget {
		t.Errorf("CompactedTokens = %d, exceeded budget %d", outcome.CompactedTokens, budget)
	}

	if outcome.ShedTurns == 0 {
		t.Errorf("expected ShedTurns > 0, got 0")
	}

	if outcome.ShedTokens <= 0 {
		t.Errorf("expected ShedTokens > 0, got %d", outcome.ShedTokens)
	}

	if outcome.ShedTokens != outcome.OriginalTokens-outcome.CompactedTokens {
		t.Errorf("ShedTokens %d != OriginalTokens %d - CompactedTokens %d",
			outcome.ShedTokens, outcome.OriginalTokens, outcome.CompactedTokens)
	}

	// Verify recent suffix turns (last 2 messages) are kept intact
	if len(compacted) < 2 {
		t.Fatalf("compacted length %d too short", len(compacted))
	}
	lastCompacted := compacted[len(compacted)-1]
	lastOriginal := messages[len(messages)-1]
	secondLastCompacted := compacted[len(compacted)-2]
	secondLastOriginal := messages[len(messages)-2]

	if lastCompacted.Content != lastOriginal.Content || lastCompacted.Role != lastOriginal.Role {
		t.Errorf("last suffix message mutated: got %+v, want %+v", lastCompacted, lastOriginal)
	}
	if secondLastCompacted.Content != secondLastOriginal.Content || secondLastCompacted.Role != secondLastOriginal.Role {
		t.Errorf("second to last suffix message mutated: got %+v, want %+v", secondLastCompacted, secondLastOriginal)
	}
}

func TestResponsesCompact_GoalsNeverDropped(t *testing.T) {
	// Injects [fak:goal] deploy production service in turn 3; verifies it survives compaction even when surrounding turns are dropped.
	goalText := "[fak:goal] deploy production service"
	messages := []Message{
		{Role: RoleSystem, Content: "System prompt for continuous integration."},
		{Role: RoleUser, Content: "First user turn starting the session."},
		{Role: RoleAssistant, Content: strings.Repeat("Volatile intermediate turn 2 with large payload. ", 30)},
		{Role: RoleUser, Content: goalText}, // Turn 3: Goal
		{Role: RoleAssistant, Content: strings.Repeat("Volatile intermediate turn 4 with large payload. ", 30)},
		{Role: RoleUser, Content: strings.Repeat("Volatile intermediate turn 5 with large payload. ", 30)},
		{Role: RoleAssistant, Content: "Recent suffix assistant message."},
		{Role: RoleUser, Content: "Recent suffix user message."},
	}

	origTokens := EstimateResponsesMessagesTokens(messages)
	budget := origTokens / 2

	compacted, outcome, err := CompactResponsesMessages(messages, budget, nil)
	if err != nil {
		t.Fatalf("CompactResponsesMessages returned error: %v", err)
	}

	if outcome.GoalsPreserved < 1 {
		t.Errorf("expected GoalsPreserved >= 1, got %d", outcome.GoalsPreserved)
	}

	// Verify turn 3 survived compaction verbatim
	goalFound := false
	for _, m := range compacted {
		if strings.Contains(m.Content, goalText) {
			goalFound = true
			if m.Role != RoleUser {
				t.Errorf("goal message role changed to %q, want %q", m.Role, RoleUser)
			}
			break
		}
	}
	if !goalFound {
		t.Fatalf("goal %q was dropped during compaction", goalText)
	}

	// Verify surrounding turns (turn 2, 4, 5) were shed
	if outcome.ShedTurns < 2 {
		t.Errorf("expected surrounding turns to be shed, got ShedTurns = %d", outcome.ShedTurns)
	}
}

func TestResponsesCompact_CASRestoreStubsCreated(t *testing.T) {
	casStore := make(map[string][]byte)
	casPut := func(b []byte) string {
		h := sha256.Sum256(b)
		digest := hex.EncodeToString(h[:])
		casStore[digest] = b
		return digest
	}

	turn2Content := strings.Repeat("Important turn 2 intermediate data to preserve in CAS. ", 20)
	turn3Content := strings.Repeat("Important turn 3 intermediate data to preserve in CAS. ", 20)

	messages := []Message{
		{Role: RoleSystem, Content: "System prompt."},
		{Role: RoleUser, Content: "First user request."},
		{Role: RoleAssistant, Content: turn2Content},
		{Role: RoleUser, Content: turn3Content},
		{Role: RoleAssistant, Content: "Recent suffix assistant."},
		{Role: RoleUser, Content: "Recent suffix user."},
	}

	origTokens := EstimateResponsesMessagesTokens(messages)
	budget := origTokens / 2

	compacted, outcome, err := CompactResponsesMessages(messages, budget, casPut)
	if err != nil {
		t.Fatalf("CompactResponsesMessages returned error: %v", err)
	}

	if outcome.RestoreStubsCreated == 0 {
		t.Fatalf("expected RestoreStubsCreated > 0, got 0")
	}

	if outcome.ShedTurns != outcome.RestoreStubsCreated {
		t.Errorf("ShedTurns %d != RestoreStubsCreated %d", outcome.ShedTurns, outcome.RestoreStubsCreated)
	}

	if len(casStore) == 0 {
		t.Fatalf("casStore was not populated by casPut")
	}

	// Check stubs in compacted messages
	stubsChecked := 0
	for i, m := range compacted {
		if strings.HasPrefix(m.Content, "[fak:compacted") {
			stubsChecked++
			if m.Role != messages[i].Role {
				t.Errorf("stub message %d role = %q, want original role %q", i, m.Role, messages[i].Role)
			}
			ref, size, turns, ok := ParseResponsesCompactStub(m.Content)
			if !ok {
				t.Fatalf("failed to parse stub: %q", m.Content)
			}
			if len(ref) != hex.EncodedLen(sha256.Size) {
				t.Errorf("stub ref %q is not a 64-char sha256 hex digest", ref)
			}
			if turns != 1 {
				t.Errorf("stub turns = %d, want 1", turns)
			}
			stored, exists := casStore[ref]
			if !exists {
				t.Errorf("stub ref %q not found in CAS store", ref)
			}
			if len(stored) != size {
				t.Errorf("stub size %d != stored byte length %d", size, len(stored))
			}
			if !strings.Contains(m.Content, "hint=\"fak_context_restore\"") {
				t.Errorf("stub missing hint=\"fak_context_restore\": %q", m.Content)
			}
		}
	}

	if stubsChecked != outcome.RestoreStubsCreated {
		t.Errorf("found %d stubs, want %d", stubsChecked, outcome.RestoreStubsCreated)
	}
}

func TestResponsesCompact_UnderBudgetUntouched(t *testing.T) {
	messages := []Message{
		{Role: RoleSystem, Content: "System prompt."},
		{Role: RoleUser, Content: "User instruction."},
		{Role: RoleAssistant, Content: "Short assistant reply."},
		{Role: RoleUser, Content: "Short user follow-up."},
		{Role: RoleAssistant, Content: "Recent assistant."},
		{Role: RoleUser, Content: "Recent user."},
	}

	origTokens := EstimateResponsesMessagesTokens(messages)
	budget := origTokens + 500 // well under budget

	compacted, outcome, err := CompactResponsesMessages(messages, budget, nil)
	if err != nil {
		t.Fatalf("CompactResponsesMessages returned error: %v", err)
	}

	if outcome.ShedTurns != 0 {
		t.Errorf("expected ShedTurns == 0, got %d", outcome.ShedTurns)
	}
	if outcome.RestoreStubsCreated != 0 {
		t.Errorf("expected RestoreStubsCreated == 0, got %d", outcome.RestoreStubsCreated)
	}
	if outcome.ShedTokens != 0 {
		t.Errorf("expected ShedTokens == 0, got %d", outcome.ShedTokens)
	}
	if outcome.CompactedTokens != outcome.OriginalTokens {
		t.Errorf("CompactedTokens %d != OriginalTokens %d", outcome.CompactedTokens, outcome.OriginalTokens)
	}
	if !outcome.PrefixAnchorPreserved {
		t.Errorf("expected PrefixAnchorPreserved == true")
	}

	if len(compacted) != len(messages) {
		t.Fatalf("compacted length %d != original length %d", len(compacted), len(messages))
	}
	for i := range messages {
		if compacted[i].Role != messages[i].Role || compacted[i].Content != messages[i].Content {
			t.Errorf("message %d was modified under budget: got %+v, want %+v", i, compacted[i], messages[i])
		}
	}
}

func TestResponsesCompact_GoalPrefixVariants(t *testing.T) {
	tests := []struct {
		name    string
		content string
		isGoal  bool
	}{
		{"bracket goal", "[fak:goal] migrate database schema", true},
		{"colon goal", "Goal: migrate database schema", true},
		{"multiline goal", "Context line 1\n[fak:goal] ship release", true},
		{"regular message", "I will work on the task now", false},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			m := Message{Role: RoleUser, Content: tt.content}
			if got := isResponsesGoalMessage(m); got != tt.isGoal {
				t.Errorf("isResponsesGoalMessage(%q) = %v, want %v", tt.content, got, tt.isGoal)
			}
		})
	}
}

// fak-test:runtime fast est=1s
func TestResponsesCompact_PairedToolSpanCompactedUnderBudget(t *testing.T) {
	t.Parallel()
	cas := map[string][]byte{}
	casPut := func(b []byte) string {
		h := sha256.Sum256(b)
		ref := hex.EncodeToString(h[:])
		cas[ref] = append([]byte(nil), b...)
		return ref
	}
	messages := []Message{
		{Role: RoleSystem, Content: "System prompt."},
		{Role: RoleUser, Content: "Inspect the codebase."},
		{Role: RoleAssistant, ToolCalls: []ToolCall{
			{ID: "call_1", Type: "function", Function: Func{Name: "read_file", Arguments: `{"path":"a.go"}`}},
		}},
		{Role: RoleTool, ToolCallID: "call_1", Name: "read_file", Content: strings.Repeat("file a line\n", 200)},
		{Role: RoleAssistant, ToolCalls: []ToolCall{
			{ID: "call_2", Type: "function", Function: Func{Name: "read_file", Arguments: `{"path":"b.go"}`}},
		}},
		{Role: RoleTool, ToolCallID: "call_2", Name: "read_file", Content: strings.Repeat("file b line\n", 200)},
		{Role: RoleAssistant, Content: "Recent assistant turn."},
		{Role: RoleUser, Content: "Recent user turn."},
	}
	origTokens := EstimateResponsesMessagesTokens(messages)
	budget := origTokens / 3

	compacted, outcome, err := CompactResponsesMessages(messages, budget, casPut)
	if err != nil {
		t.Fatalf("CompactResponsesMessages: %v", err)
	}
	if outcome.CompactedTokens > budget {
		t.Fatalf("CompactedTokens=%d exceeded budget=%d (tool-heavy middle spans were not compacted)", outcome.CompactedTokens, budget)
	}
	if outcome.ShedTurns < 2 || outcome.RestoreStubsCreated == 0 {
		t.Fatalf("expected paired tool span to be shed, got outcome=%+v", outcome)
	}
	// Verify no orphaned tool_call or tool_result remains.
	seenCalls := map[string]bool{}
	for _, m := range compacted {
		for _, tc := range m.ToolCalls {
			seenCalls[tc.ID] = true
		}
		if m.Role == RoleTool && !seenCalls[m.ToolCallID] {
			t.Fatalf("orphaned tool result %q after compaction", m.ToolCallID)
		}
	}
	if len(cas) == 0 {
		t.Fatal("expected CAS to store compacted tool span")
	}
}

// fak-test:runtime fast est=1s
func TestResponsesCompact_PreservesOriginalRoleOnStubs(t *testing.T) {
	t.Parallel()
	messages := []Message{
		{Role: RoleSystem, Content: "System prompt."},
		{Role: RoleUser, Content: "First user turn."},
		{Role: RoleAssistant, Content: strings.Repeat("Long assistant turn. ", 80)},
		{Role: RoleUser, Content: strings.Repeat("Long user turn that must keep RoleUser. ", 80)},
		{Role: RoleAssistant, Content: "Recent assistant."},
		{Role: RoleUser, Content: "Recent user."},
	}
	compacted, outcome, err := CompactResponsesMessages(messages, 1, nil)
	if err != nil {
		t.Fatalf("CompactResponsesMessages: %v", err)
	}
	if outcome.ShedTurns < 2 {
		t.Fatalf("expected both middle turns shed, got %d", outcome.ShedTurns)
	}
	if compacted[2].Role != RoleAssistant {
		t.Errorf("compacted[2].Role = %q, want %q", compacted[2].Role, RoleAssistant)
	}
	if compacted[3].Role != RoleUser {
		t.Errorf("compacted[3].Role = %q, want %q (must preserve RoleUser)", compacted[3].Role, RoleUser)
	}
}
