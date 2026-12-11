package agent

import (
	"fmt"
	"os"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/ggufload"
	"github.com/anthony-chaudhary/fak/internal/tokenizer"
)

func inkling2ServeconcPrefix(words int) string {
	var sb strings.Builder
	sb.WriteString("You are a coding subagent. Follow the tool contract below exactly.\n")
	for i := 0; i < words; i++ {
		fmt.Fprintf(&sb, "rule%d ", i%997)
		if i%40 == 39 {
			sb.WriteString("\n")
		}
	}
	return sb.String()
}

func TestInkling2ServedPromptTokenParityWithLlamaServer(t *testing.T) {
	path := os.Getenv("FAK_INKLING2_GGUF")
	if path == "" {
		t.Skip("FAK_INKLING2_GGUF not set; skipping Inkling 2 served prompt token parity")
	}
	f, err := ggufload.Open(path)
	if err != nil {
		t.Fatalf("open %s: %v", path, err)
	}
	gt, ok := f.GGMLTokenizer()
	if !ok {
		t.Fatalf("%s has no embedded BPE tokenizer", path)
	}
	tok, err := tokenizer.FromGGML(gt.Tokens, gt.Merges, gt.TokenTypes, gt.Pre)
	if err != nil {
		t.Fatalf("FromGGML: %v", err)
	}
	task := Message{Role: RoleUser, Content: "Task 1-0: list three file names a Go repo usually has, one per line."}
	for _, tc := range []struct {
		name     string
		messages []Message
		llama    int
	}{
		{"serveconc 50-word prefix", []Message{{Role: RoleSystem, Content: inkling2ServeconcPrefix(50)}, task}, 155},
		{"serveconc 1800-word prefix", []Message{{Role: RoleSystem, Content: inkling2ServeconcPrefix(1800)}, task}, 3698},
		{"probe", []Message{{Role: RoleUser, Content: "Write a Go function that reverses a slice of integers."}}, 27},
	} {
		ids, err := tok.Encode(renderInkling2Chat(tc.messages, nil, SampleParams{ReasoningEffort: "0.9"}))
		if err != nil {
			t.Fatalf("%s: encode: %v", tc.name, err)
		}
		if len(ids) != tc.llama {
			t.Errorf("%s: fak prompt tokens = %d, llama-server reported %d (pre=%q)", tc.name, len(ids), tc.llama, gt.Pre)
		}
		defaultIDs, err := tok.Encode(renderInkling2Chat(tc.messages, nil, SampleParams{}))
		if err != nil {
			t.Fatalf("%s: encode default effort: %v", tc.name, err)
		}
		if len(defaultIDs) != tc.llama-2 {
			t.Errorf("%s: fak default-effort prompt tokens = %d, want %d", tc.name, len(defaultIDs), tc.llama-2)
		}
	}
}
