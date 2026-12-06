package contextfs

import (
	"bytes"
	"errors"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/abi"
)

func TestParseURIRejectsNonNativeAndTraversal(t *testing.T) {
	if _, err := ParseURI("viking://resources/a/u/g/doc.md"); !errors.Is(err, ErrUnsupportedScheme) {
		t.Fatalf("viking:// error = %v, want ErrUnsupportedScheme", err)
	}
	for _, bad := range []string{
		"",
		"context://unknown/a/u/g/doc.md",
		"context://resources/a/u/g/../secret.md",
		"context://resources/../u/g/doc.md",
		"context://resources/a/u/g/./doc.md",
		"context://resources/a/u/g/sub\\doc.md",
		"context://resources/a/u/g/doc.md?raw=1",
		"context://resources/a/u/g",
	} {
		if _, err := ParseURI(bad); err == nil {
			t.Fatalf("ParseURI(%q) succeeded, want error", bad)
		}
	}
	u, err := ParseURI("context://memories/acct1/user1/agent1/notes/plan.md")
	if err != nil {
		t.Fatalf("ParseURI valid: %v", err)
	}
	if u.Canonical != "context://memories/acct1/user1/agent1/notes/plan.md" || u.Kind != KindMemories {
		t.Fatalf("parsed URI = %+v", u)
	}
}

func TestStoreProgressiveReadScopeTrustAndBudget(t *testing.T) {
	store := NewStore()
	scope := Scope{Account: "acct-a", User: "user-1", Agent: "agent-alpha"}
	otherScope := Scope{Account: "acct-b", User: "user-1", Agent: "agent-alpha"}

	nodes := []struct {
		uri        string
		title      string
		durability Durability
		body       []byte
	}{
		{
			uri:        "context://resources/acct-a/user-1/agent-alpha/guides/policy.md",
			title:      "Policy Guide",
			durability: DurabilityDurable,
			body:       []byte("Line 1 policy summary\n" + strings.Repeat("detailed policy payload line\n", 40)),
		},
		{
			uri:        "context://memories/acct-a/user-1/agent-alpha/session/note.txt",
			title:      "Session Note",
			durability: DurabilitySession,
			body:       []byte("Remember to verify deterministic checksums\n" + strings.Repeat("extra context detail ", 30)),
		},
		{
			uri:        "context://skills/acct-a/user-1/agent-alpha/verify/SKILL.md",
			title:      "Verify Skill",
			durability: DurabilityDurable,
			body:       []byte("Run focused go test before landing\n" + strings.Repeat("step body ", 30)),
		},
	}

	for _, n := range nodes {
		wrec, err := store.Put(WriteRequest{
			URI:        n.uri,
			Caller:     scope,
			Title:      n.title,
			Content:    n.body,
			Taint:      abi.TaintTrusted,
			Durability: n.durability,
			Producer:   "contextfs-test",
			Tags:       []string{"v1", "spine"},
		})
		if err != nil {
			t.Fatalf("Put(%s): %v", n.uri, err)
		}
		if wrec.CanonicalURI != n.uri || wrec.Version != 1 || wrec.Bytes != len(n.body) {
			t.Fatalf("unexpected write receipt: %+v", wrec)
		}

		l0, err := store.Read(ReadRequest{URI: n.uri, Caller: scope, Level: LevelL0, BudgetBytes: maxL0Bytes})
		if err != nil {
			t.Fatalf("Read L0(%s): %v", n.uri, err)
		}
		l1, err := store.Read(ReadRequest{URI: n.uri, Caller: scope, Level: LevelL1, BudgetBytes: maxL1Bytes})
		if err != nil {
			t.Fatalf("Read L1(%s): %v", n.uri, err)
		}
		l2, err := store.Read(ReadRequest{URI: n.uri, Caller: scope, Level: LevelL2, BudgetBytes: len(n.body) + 16})
		if err != nil {
			t.Fatalf("Read L2(%s): %v", n.uri, err)
		}
		if len(l0.Content) == 0 || len(l1.Content) <= len(l0.Content) || !bytes.Equal(l2.Content, n.body) {
			t.Fatalf("progressive levels invalid for %s: l0=%d l1=%d l2=%d", n.uri, len(l0.Content), len(l1.Content), len(l2.Content))
		}
		if !l0.View.IsValid(wrec.Digest) || !l2.View.IsValid(wrec.Digest) {
			t.Fatalf("memview invalid for %s", n.uri)
		}
		if l2.Receipt.Digest != wrec.Digest || l2.Receipt.Durability != n.durability {
			t.Fatalf("read receipt mismatch: %+v vs %+v", l2.Receipt, wrec)
		}

		if _, err := store.Read(ReadRequest{URI: n.uri, Caller: otherScope, Level: LevelL0}); !errors.Is(err, ErrCrossScope) {
			t.Fatalf("cross-scope read error = %v, want ErrCrossScope", err)
		}
		if over, err := store.Read(ReadRequest{URI: n.uri, Caller: scope, Level: LevelL2, BudgetBytes: 32}); !errors.Is(err, ErrBudgetExceeded) || len(over.Content) != 0 {
			t.Fatalf("over-budget L2 = (%d bytes, %v), want ErrBudgetExceeded with empty content", len(over.Content), err)
		}
		if overTok, err := store.Read(ReadRequest{URI: n.uri, Caller: scope, Level: LevelL2, BudgetTokens: 2}); !errors.Is(err, ErrBudgetExceeded) || len(overTok.Content) != 0 {
			t.Fatalf("over-token L2 = (%d bytes, %v), want ErrBudgetExceeded", len(overTok.Content), err)
		}
	}

	l0Repeat, err := store.Read(ReadRequest{URI: nodes[0].uri, Caller: scope, Level: LevelL0})
	l0First, _ := store.Read(ReadRequest{URI: nodes[0].uri, Caller: scope, Level: LevelL0})
	if err != nil || !bytes.Equal(l0First.Content, l0Repeat.Content) {
		t.Fatalf("L0 not deterministic: %v", err)
	}

	quarantinedURI := "context://memories/acct-a/user-1/agent-alpha/quarantined.txt"
	if _, err := store.Put(WriteRequest{
		URI:     quarantinedURI,
		Caller:  scope,
		Content: []byte("secret"),
		Taint:   abi.TaintQuarantined,
	}); err != nil {
		t.Fatal(err)
	}
	if res, err := store.Read(ReadRequest{URI: quarantinedURI, Caller: scope, Level: LevelL2, AllowTainted: true}); !errors.Is(err, ErrPolicyDenied) || len(res.Content) != 0 {
		t.Fatalf("quarantined read = (%d bytes, %v), want ErrPolicyDenied", len(res.Content), err)
	}

	taintedURI := "context://memories/acct-a/user-1/agent-alpha/tainted.txt"
	if _, err := store.Put(WriteRequest{
		URI:     taintedURI,
		Caller:  scope,
		Content: []byte("untrusted"),
		Taint:   abi.TaintTainted,
	}); err != nil {
		t.Fatal(err)
	}
	if _, err := store.Read(ReadRequest{URI: taintedURI, Caller: scope, Level: LevelL0}); !errors.Is(err, ErrPolicyDenied) {
		t.Fatalf("tainted read without opt-in error = %v, want ErrPolicyDenied", err)
	}
}
