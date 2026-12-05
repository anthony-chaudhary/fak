package codetools

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"
	"testing"
)

func TestReadBatching(t *testing.T) {
	root := t.TempDir()
	mustWrite(t, root+"/a.txt", "a1\na2\na3\n")
	mustWrite(t, root+"/b.txt", "b1\nb2\nb3\n")
	ts, err := New(Config{Root: root, Policy: Policy{Allow: map[string]bool{ToolRead: true}}})
	if err != nil {
		t.Fatal(err)
	}

	t.Run("batch_window_and_versions", func(t *testing.T) {
		out, isErr := ts.read(context.Background(), argsOf(t, ReadArgs{
			FilePaths: []string{"a.txt", "b.txt"},
			Offset:    2,
			Limit:     1,
		}))
		if isErr {
			t.Fatalf("unexpected error: %s", out)
		}
		var resp struct {
			Files []readBatchEntry `json:"files"`
		}
		if err := json.Unmarshal(out, &resp); err != nil {
			t.Fatal(err)
		}
		if len(resp.Files) != 2 {
			t.Fatalf("got %d files, want 2", len(resp.Files))
		}
		if resp.Files[0].FilePath != "a.txt" || resp.Files[0].Content != "a2" || resp.Files[0].Version == "" {
			t.Fatalf("unexpected first entry: %+v", resp.Files[0])
		}
		if resp.Files[1].FilePath != "b.txt" || resp.Files[1].Content != "b2" || resp.Files[1].Version == "" {
			t.Fatalf("unexpected second entry: %+v", resp.Files[1])
		}
	})

	t.Run("partial_not_found", func(t *testing.T) {
		out, isErr := ts.read(context.Background(), argsOf(t, ReadArgs{
			FilePaths: []string{"a.txt", "missing.txt"},
		}))
		if isErr {
			t.Fatalf("partial batch should not fail whole call: %s", out)
		}
		var resp struct {
			Files []readBatchEntry `json:"files"`
		}
		if err := json.Unmarshal(out, &resp); err != nil {
			t.Fatal(err)
		}
		if len(resp.Files) != 2 || resp.Files[0].Error != nil || resp.Files[1].Error == nil || resp.Files[1].Error.Code != CodeNotFound {
			t.Fatalf("unexpected partial response: %+v", resp.Files)
		}
	})

	t.Run("all_missing_returns_error", func(t *testing.T) {
		out, isErr := ts.read(context.Background(), argsOf(t, ReadArgs{
			FilePaths: []string{"missing1.txt", "missing2.txt"},
		}))
		if !isErr || errCode(t, out) != CodeNotFound {
			t.Fatalf("expected NOT_FOUND error, got isErr=%v out=%s", isErr, out)
		}
	})

	t.Run("validation_and_confinement", func(t *testing.T) {
		if _, r := ts.targetOf(ToolRead, argsOf(t, ReadArgs{FilePath: "a.txt", FilePaths: []string{"b.txt"}})); r == nil || r.Code != CodeMalformed {
			t.Fatalf("expected MALFORMED for both file_path and file_paths, got %v", r)
		}
		if _, r := ts.targetOf(ToolRead, argsOf(t, ReadArgs{FilePaths: []string{"a.txt", "../escape.txt"}})); r == nil || r.Code != CodePathEscape {
			t.Fatalf("expected PATH_ESCAPE for escaping batch entry, got %v", r)
		}
		tooMany := make([]string, maxBatchReadFiles+1)
		for i := range tooMany {
			tooMany[i] = fmt.Sprintf("f%d.txt", i)
		}
		if _, r := ts.targetOf(ToolRead, argsOf(t, ReadArgs{FilePaths: tooMany})); r == nil || r.Code != CodeTooLarge {
			t.Fatalf("expected TOO_LARGE for oversized batch, got %v", r)
		}
	})
}

func TestEditConflictStructuredFeedback(t *testing.T) {
	root := t.TempDir()
	var lines []string
	for i := 1; i <= 30; i++ {
		if i == 15 {
			lines = append(lines, "func target() {", "\treturn 42", "}")
		} else {
			lines = append(lines, fmt.Sprintf("line %d filler", i))
		}
	}
	mustWrite(t, root+"/main.go", strings.Join(lines, "\n")+"\n")
	mustWrite(t, root+"/dup.go", "alpha\nrepeat\nbeta\nrepeat\ngamma\n")

	ts, err := New(Config{Root: root, Policy: Policy{Allow: map[string]bool{ToolRead: true, ToolEdit: true}}})
	if err != nil {
		t.Fatal(err)
	}

	t.Run("zero_match_provides_nearest_line_and_window", func(t *testing.T) {
		ver := observedVersion(t, ts, "main.go")
		out, isErr := ts.edit(context.Background(), argsOf(t, EditArgs{
			FilePath:        "main.go",
			OldString:       "func target() {\n\treturn 99\n}",
			NewString:       "func target() {\n\treturn 100\n}",
			ExpectedVersion: ver,
		}))
		if !isErr {
			t.Fatalf("expected EDIT_CONFLICT, got %s", out)
		}
		var payload struct {
			Error Refusal `json:"error"`
		}
		if err := json.Unmarshal(out, &payload); err != nil {
			t.Fatal(err)
		}
		if payload.Error.Code != CodeEditConflict {
			t.Fatalf("code = %q, want %q", payload.Error.Code, CodeEditConflict)
		}
		if payload.Error.MatchCount == nil || *payload.Error.MatchCount != 0 {
			t.Fatalf("match_count = %v, want 0", payload.Error.MatchCount)
		}
		if payload.Error.NearestLine != 15 {
			t.Fatalf("nearest_line = %d, want 15", payload.Error.NearestLine)
		}
		if payload.Error.SimilarityPct <= 0 {
			t.Fatalf("similarity_pct = %d, want > 0", payload.Error.SimilarityPct)
		}
		if payload.Error.SuggestedOffset != 5 || payload.Error.SuggestedLimit < 30 {
			t.Fatalf("unexpected suggested window: offset=%d limit=%d", payload.Error.SuggestedOffset, payload.Error.SuggestedLimit)
		}
	})

	t.Run("multi_match_provides_match_lines", func(t *testing.T) {
		ver := observedVersion(t, ts, "dup.go")
		out, isErr := ts.edit(context.Background(), argsOf(t, EditArgs{
			FilePath:        "dup.go",
			OldString:       "repeat",
			NewString:       "unique",
			ExpectedVersion: ver,
		}))
		if !isErr {
			t.Fatalf("expected EDIT_CONFLICT, got %s", out)
		}
		var payload struct {
			Error Refusal `json:"error"`
		}
		if err := json.Unmarshal(out, &payload); err != nil {
			t.Fatal(err)
		}
		if payload.Error.Code != CodeEditConflict {
			t.Fatalf("code = %q, want %q", payload.Error.Code, CodeEditConflict)
		}
		if payload.Error.MatchCount == nil || *payload.Error.MatchCount != 2 {
			t.Fatalf("match_count = %v, want 2", payload.Error.MatchCount)
		}
		if len(payload.Error.MatchLines) != 2 || payload.Error.MatchLines[0] != 2 || payload.Error.MatchLines[1] != 4 {
			t.Fatalf("match_lines = %v, want [2 4]", payload.Error.MatchLines)
		}
		if !strings.Contains(payload.Error.Detail, "[2 4]") {
			t.Fatalf("detail missing line numbers: %s", payload.Error.Detail)
		}
	})
}
