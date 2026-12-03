package devcmd

import (
	"strings"
	"testing"
)

func TestExactSectionRepairsNameHeading(t *testing.T) {
	got := exactSectionRepairs([]string{"witness", "definition_of_done", "nope"})
	if len(got) != 2 || !strings.Contains(got[0], `"## Witness"`) || !strings.Contains(got[1], `"## Definition of done"`) {
		t.Fatalf("got %v", got)
	}
}
