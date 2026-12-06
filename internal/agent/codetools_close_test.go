package agent

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/abi"
	"github.com/anthony-chaudhary/fak/internal/codetools"
)

func TestReArmDrainsInFlightAndRoutesNewCallsToReplacement(t *testing.T) {
	DisarmCodeTools()
	t.Cleanup(DisarmCodeTools)

	rootA := t.TempDir()
	rootB := t.TempDir()
	if err := os.WriteFile(filepath.Join(rootA, "a.txt"), []byte("from-A"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(rootB, "b.txt"), []byte("from-B"), 0o600); err != nil {
		t.Fatal(err)
	}

	if _, err := ArmCodeTools(rootA); err != nil {
		t.Fatalf("ArmCodeTools(rootA): %v", err)
	}
	first := armedCodeTools.Load()
	if first == nil {
		t.Fatal("expected rootA toolset to be armed")
	}

	entered := make(chan struct{})
	release := make(chan struct{})
	first.SetOpHook(func() {
		close(entered)
		<-release
	})

	type readRes struct {
		out   []byte
		isErr bool
	}
	inFlightDone := make(chan readRes, 1)
	go func() {
		out, isErr := first.Read(context.Background(), mustMarshal(t, map[string]string{"file_path": "a.txt"}))
		inFlightDone <- readRes{out: out, isErr: isErr}
	}()
	<-entered

	rearmDone := make(chan error, 1)
	go func() {
		_, err := ArmCodeTools(rootB)
		rearmDone <- err
	}()

	for !first.Closed() || armedCodeTools.Load() == first {
		runtime.Gosched()
	}

	select {
	case err := <-rearmDone:
		t.Fatalf("ArmCodeTools returned before in-flight op drained: %v", err)
	default:
	}

	second := armedCodeTools.Load()
	if second == nil || second == first {
		t.Fatalf("expected replacement toolset, got %v", second)
	}

	verdict := first.Adjudicate(context.Background(), &abi.ToolCall{
		Tool: codetools.ToolRead,
		Args: abi.Ref{Kind: abi.RefInline, Inline: mustMarshal(t, map[string]string{"file_path": "a.txt"})},
	})
	if verdict.Kind != abi.VerdictDeny {
		t.Fatalf("displaced toolset must refuse new adjudication, got %v", verdict.Kind)
	}
	if _, isErr := first.Read(context.Background(), mustMarshal(t, map[string]string{"file_path": "a.txt"})); !isErr {
		t.Fatal("displaced toolset must refuse new direct execution")
	}

	outB, isErrB := second.Read(context.Background(), mustMarshal(t, map[string]string{"file_path": "b.txt"}))
	if isErrB || !strings.Contains(string(outB), "from-B") {
		t.Fatalf("replacement toolset read failed: isErr=%v out=%s", isErrB, string(outB))
	}

	close(release)

	resA := <-inFlightDone
	if resA.isErr || !strings.Contains(string(resA.out), "from-A") {
		t.Fatalf("in-flight op on displaced toolset failed: isErr=%v out=%s", resA.isErr, string(resA.out))
	}
	if err := <-rearmDone; err != nil {
		t.Fatalf("ArmCodeTools(rootB): %v", err)
	}

	first.Close()
	if !first.Closed() {
		t.Fatal("displaced toolset must remain closed")
	}
}

func TestDisarmClosesActiveToolset(t *testing.T) {
	DisarmCodeTools()

	if _, err := ArmCodeTools(t.TempDir()); err != nil {
		t.Fatalf("ArmCodeTools: %v", err)
	}
	ts := armedCodeTools.Load()
	if ts == nil {
		t.Fatal("expected armed toolset")
	}

	DisarmCodeTools()
	if !ts.Closed() {
		t.Fatal("active toolset was not closed on disarm")
	}
	if armedCodeTools.Load() != nil {
		t.Fatal("disarm left a live toolset armed")
	}

	DisarmCodeTools()
}

func mustMarshal(t *testing.T, v any) []byte {
	t.Helper()
	b, err := json.Marshal(v)
	if err != nil {
		t.Fatal(err)
	}
	return b
}
