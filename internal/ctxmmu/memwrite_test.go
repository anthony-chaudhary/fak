package ctxmmu_test

import (
	"bytes"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/abi"
	"github.com/anthony-chaudhary/fak/internal/ctxmmu"
)

func wordsFact(n int) string {
	words := []string{
		"the", "trunk", "guard", "refuses", "any", "commit", "made", "off",
		"main", "branch", "so", "every", "worker", "must", "land", "its",
		"diff", "back", "through", "serialized", "worktree", "verb", "under",
		"a", "lane", "lease", "before", "another", "loop", "starts",
	}
	for len(words) < n {
		words = append(words, words[len(words)%30]+"x")
	}
	return strings.Join(words[:n], " ")
}

func TestMemWriteAdmitsCleanFact(t *testing.T) {
	a := ctxmmu.NewMemoryWriteAdjudicator()
	v := a.AdmitWrite([]byte("the release pipeline signs artifacts with the org key before publishing"))
	if !v.Admit || v.Reason != abi.ReasonNone {
		t.Fatalf("clean fact refused: %+v", v)
	}
	if v.Witness == "" {
		t.Fatalf("admit verdict must still carry a witness claim")
	}
}

func TestMemWriteRefusesOversizeVerbatim(t *testing.T) {
	a := ctxmmu.NewMemoryWriteAdjudicator()
	body := bytes.Repeat([]byte("distinct words flow onward here "), (ctxmmu.MemoryWriteMaxBytes/32)+2)
	if len(body) <= ctxmmu.MemoryWriteMaxBytes {
		t.Fatalf("fixture must exceed MemoryWriteMaxBytes")
	}
	v := a.AdmitWrite(body)
	if v.Admit || v.Reason != abi.ReasonOversize {
		t.Fatalf("oversize verbatim blob not refused OVERSIZE: %+v", v)
	}
	if !strings.Contains(v.Witness, "OVERSIZE") || !strings.Contains(v.Witness, "byte") {
		t.Fatalf("witness must name the closed-vocabulary reason and the measured bound: %q", v.Witness)
	}
}

func TestMemWriteRefusesSecretShapedAndRedactsWitness(t *testing.T) {
	a := ctxmmu.NewMemoryWriteAdjudicator()
	const leaked = "sk-abcdef0123456789abcdef0123"
	v := a.AdmitWrite([]byte("prod api key is " + leaked))
	if v.Admit || v.Reason != abi.ReasonSecretExfil {
		t.Fatalf("secret-shaped write not refused SECRET_EXFIL: %+v", v)
	}
	if !strings.Contains(v.Witness, "SECRET_EXFIL") {
		t.Fatalf("witness must cite the closed-vocabulary reason: %q", v.Witness)
	}
	if strings.Contains(v.Witness, leaked) {
		t.Fatalf("witness echoed the secret bytes: %q", v.Witness)
	}
}

func TestMemWriteSecretPrecedesOversize(t *testing.T) {
	a := ctxmmu.NewMemoryWriteAdjudicator()
	body := append(bytes.Repeat([]byte("distinct words flow onward here "), (ctxmmu.MemoryWriteMaxBytes/32)+2),
		[]byte("api_key=sk-abcdef0123456789abcdef0123")...)
	v := a.AdmitWrite(body)
	if v.Admit || v.Reason != abi.ReasonSecretExfil {
		t.Fatalf("oversize+secret body must cite SECRET_EXFIL, got %+v", v)
	}
}

func TestMemWriteRefusesNearDuplicate(t *testing.T) {
	a := ctxmmu.NewMemoryWriteAdjudicator()
	orig := wordsFact(30)
	a.Note("mem-001", []byte(orig))

	v := a.AdmitWrite([]byte(orig))
	if v.Admit || v.Reason != ctxmmu.ReasonMemoryNearDuplicate {
		t.Fatalf("exact re-save not refused: %+v", v)
	}
	if v.DuplicateOf != "mem-001" || !strings.Contains(v.Witness, "mem-001") {
		t.Fatalf("duplicate refusal must witness the matched entry id: %+v", v)
	}
	if !strings.Contains(v.Witness, ctxmmu.ReasonMemoryNearDuplicateName) {
		t.Fatalf("witness must cite the registered reason name: %q", v.Witness)
	}

	edited := strings.Replace(orig, "serialized", "locked", 1)
	if edited == orig {
		t.Fatalf("fixture must actually differ")
	}
	if v := a.AdmitWrite([]byte(edited)); v.Admit || v.Reason != ctxmmu.ReasonMemoryNearDuplicate {
		t.Fatalf("one-word-edit re-save not refused as near-duplicate: %+v", v)
	}

	fresh := "memory writes are adjudicated by structure before landing so an oversize or secret shaped entry is refused with a closed vocabulary reason"
	if v := a.AdmitWrite([]byte(fresh)); !v.Admit {
		t.Fatalf("distinct fact wrongly refused as duplicate: %+v", v)
	}
}

func TestMemWriteAdmitDoesNotNoteItself(t *testing.T) {
	a := ctxmmu.NewMemoryWriteAdjudicator()
	body := []byte(wordsFact(30))
	if v := a.AdmitWrite(body); !v.Admit {
		t.Fatalf("first admit: %+v", v)
	}
	if v := a.AdmitWrite(body); !v.Admit {
		t.Fatalf("resubmit after unlanded admit must still admit: %+v", v)
	}
	a.Note("mem-002", body)
	if v := a.AdmitWrite(body); v.Admit {
		t.Fatalf("resubmit after Note must refuse: %+v", v)
	}
}

func TestMemWriteNotedLedgerIsBounded(t *testing.T) {
	a := ctxmmu.NewMemoryWriteAdjudicatorWithLimit(1)
	first := []byte(wordsFact(30))
	second := []byte("memory writes are adjudicated by structure before landing so junk is refused")
	a.Note("old", first)
	a.Note("new", second) // evicts "old"
	if got := a.NotedLen(); got != 1 {
		t.Fatalf("noted ledger not bounded: len=%d", got)
	}
	if v := a.AdmitWrite(first); !v.Admit {
		t.Fatalf("evicted entry must stop blocking its duplicate: %+v", v)
	}
	if v := a.AdmitWrite(second); v.Admit {
		t.Fatalf("surviving entry must still block its duplicate: %+v", v)
	}
}

func TestMemWriteReasonRegistered(t *testing.T) {
	if got := abi.ReasonName(ctxmmu.ReasonMemoryNearDuplicate); got != ctxmmu.ReasonMemoryNearDuplicateName {
		t.Fatalf("ReasonName = %q, want %q", got, ctxmmu.ReasonMemoryNearDuplicateName)
	}
	c, ok := abi.ReasonByName(ctxmmu.ReasonMemoryNearDuplicateName)
	if !ok || c != ctxmmu.ReasonMemoryNearDuplicate {
		t.Fatalf("ReasonByName = %v,%v", c, ok)
	}
}
