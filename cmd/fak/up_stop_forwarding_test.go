package main

import (
	"encoding/json"
	"net/http"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/gateway"
)

// fak-test:runtime medium est=500ms lane=default
func TestTurnkeyRequestStopReachesNativePlanner(t *testing.T) {
	server := upStructuredNativeServer(t)
	for _, route := range []string{"chat", "completions"} {
		t.Run(route+"/buffered", func(t *testing.T) {
			control, _ := turnkeyStopBuffered(t, server, route, "")
			first := []rune(control)
			if len(first) == 0 {
				t.Fatal("control emitted no text to stop on")
			}
			stop, err := json.Marshal(string(first[0]))
			if err != nil {
				t.Fatal(err)
			}
			got, finish := turnkeyStopBuffered(t, server, route, `"stop":`+string(stop))
			if got != "" || finish != "stop" {
				t.Fatalf("control %q, stop %s: got %q / %s, want empty / stop", control, stop, got, finish)
			}
		})
		t.Run(route+"/structured-stream", func(t *testing.T) {
			status, raw := upStructuredPost(t, server, route, upStructuredBody(route, true, `"guided_choice":["abSx"],"stop":["S"]`))
			if status != http.StatusOK {
				t.Fatalf("HTTP %d: %s", status, raw)
			}
			var content strings.Builder
			var finish string
			done := false
			for _, line := range strings.Split(string(raw), "\n") {
				data, ok := strings.CutPrefix(line, "data: ")
				if !ok {
					continue
				}
				if data == "[DONE]" {
					done = true
					continue
				}
				var frame struct {
					Choices []struct {
						Text         string            `json:"text"`
						Delta        gateway.ChatDelta `json:"delta"`
						FinishReason string            `json:"finish_reason"`
					}
					Error json.RawMessage `json:"error"`
				}
				if err := json.Unmarshal([]byte(data), &frame); err != nil || len(frame.Error) != 0 {
					t.Fatalf("stream error: %v / %s", err, data)
				}
				for _, choice := range frame.Choices {
					piece := choice.Text + choice.Delta.Content
					if piece != "" && (finish != "" || done) {
						t.Fatalf("content after terminal frame: %q", piece)
					}
					content.WriteString(piece)
					if choice.FinishReason != "" {
						finish = choice.FinishReason
					}
				}
			}
			if content.String() != "ab" || finish != "stop" || !done {
				t.Fatalf("expected ab, stop, and [DONE]; got %q / %s / %v", content.String(), finish, done)
			}
		})
	}
}

func turnkeyStopBuffered(t *testing.T, server *turnkeyServer, route, extra string) (string, string) {
	t.Helper()
	status, raw := upStructuredPost(t, server, route, upStructuredBody(route, false, extra))
	var result struct {
		Choices []struct {
			Message      struct{ Content string }
			Text         string
			FinishReason string `json:"finish_reason"`
		}
	}
	if err := json.Unmarshal(raw, &result); err != nil || status != http.StatusOK || len(result.Choices) != 1 {
		t.Fatalf("completion HTTP %d: %s (%v)", status, raw, err)
	}
	choice := result.Choices[0]
	return choice.Text + choice.Message.Content, choice.FinishReason
}
