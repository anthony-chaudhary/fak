package main

import (
	"bytes"
	"context"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/cmd/internal/democapture"
	"github.com/anthony-chaudhary/fak/internal/harnessweb"
)

func TestCapturedSelfcheckReceipt(t *testing.T) {
	var stdout, stderr bytes.Buffer
	if code := harnessweb.Run(context.Background(), &stdout, &stderr, []string{"--selfcheck"}); code != 0 {
		t.Fatalf("selfcheck exit=%d stderr=%s", code, stderr.String())
	}
	if stderr.Len() != 0 {
		t.Fatalf("selfcheck wrote stderr: %s", stderr.String())
	}
	for _, want := range []string{
		"HARNESS_WEB_SELFCHECK ok",
		"protocol=fak.harness.run/v1",
		"normal=8 resumed=2 approval=4 failure=3",
		"skins=2 runs=3 goals=1 dashboards=8",
		"personalities=1",
		"html_sha256=5ff5bcfc86a583706b7d01f00e721e6037586256416f91be3a28fdbea8088fff",
	} {
		if !strings.Contains(stdout.String(), want) {
			t.Fatalf("receipt missing %q: %s", want, stdout.String())
		}
	}
	if err := democapture.MatchMarkdown("EXAMPLE-OUTPUT.md", stdout.Bytes()); err != nil {
		t.Fatal(err)
	}
}
