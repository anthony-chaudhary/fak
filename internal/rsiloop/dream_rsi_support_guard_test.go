package rsiloop

import "testing"

func TestDreamRSISupportGuard(t *testing.T) {
	tree, err := BuildAttemptTree("root", []AttemptNode{
		{ID: "a1", ParentID: "root", Seq: 1},
		{ID: "a2", ParentID: "a1", Seq: 2},
	})
	if err != nil {
		t.Fatal(err)
	}
	revealed := map[string]bool{"root": true, "a1": true}
	audit := AuditSupport(tree, revealed, []string{"a1", "a2", "bogus"})
	if audit.TotalActions != 3 || audit.OutOfSupportActions != 2 || audit.PrefixViolations != 2 {
		t.Fatalf("unexpected support audit: %+v", audit)
	}
}
