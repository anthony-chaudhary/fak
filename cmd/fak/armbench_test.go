package main

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/armbench"
)

// fak-test:runtime fast est=100ms lane=default
func TestArmbenchComparisonLedgerCLI(t *testing.T) {
	dir := t.TempDir()
	manifest := armbench.DemoManifest()
	a, err := armbench.Execute(context.Background(), manifest, armbench.DemoCorpus(), &armbench.FakeProvider{}, &armbench.FakeGrader{}, armbench.Options{})
	if err != nil {
		t.Fatal(err)
	}
	b, err := armbench.Execute(context.Background(), manifest, armbench.DemoCorpus(), &armbench.FakeProvider{}, &armbench.FakeGrader{FailArm: manifest.Arms[0].ID}, armbench.Options{})
	if err != nil {
		t.Fatal(err)
	}
	aBytes, err := armbench.MarshalRun(a)
	if err != nil {
		t.Fatal(err)
	}
	bBytes, err := armbench.MarshalRun(b)
	if err != nil {
		t.Fatal(err)
	}
	aPath, bPath := filepath.Join(dir, "a.json"), filepath.Join(dir, "b.json")
	if err := os.WriteFile(aPath, aBytes, 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(bPath, bBytes, 0o600); err != nil {
		t.Fatal(err)
	}
	p := armbench.ExecutionProvenance{
		Redacted:    true,
		Command:     []string{"fak", "armbench", "run", "--manifest", "[redacted-path]"},
		Worker:      "worker-fixture",
		Environment: []armbench.ProvenanceField{{Name: "os", Value: "fixture"}},
		Modules:     []armbench.ProvenanceField{{Name: "fak", Value: "70032d4a"}},
	}
	pBytes, err := json.Marshal(armbench.ComparisonProvenance{A: p, B: p})
	if err != nil {
		t.Fatal(err)
	}
	pPath := filepath.Join(dir, "provenance.json")
	if err := os.WriteFile(pPath, pBytes, 0o600); err != nil {
		t.Fatal(err)
	}
	outPath := filepath.Join(dir, "comparison.json")
	var stdout, stderr bytes.Buffer
	code := runArmbench(&stdout, &stderr, []string{
		"comparison-ledger", "--a", aPath, "--a-sha256", armbenchTestDigest(aBytes),
		"--b", bPath, "--b-sha256", armbenchTestDigest(bBytes),
		"--provenance", pPath, "--observed-at", "2026-12-02T00:00:00Z",
		"--out", outPath, "--json",
	})
	if code != 0 {
		t.Fatalf("code=%d stderr=%s", code, stderr.String())
	}
	ledger, err := armbench.UnmarshalComparisonLedger(stdout.Bytes())
	if err != nil {
		t.Fatal(err)
	}
	if len(ledger.Classes) != 1 || ledger.Classes[0] != armbench.DriftMeasuredRegression {
		t.Fatalf("classes = %v", ledger.Classes)
	}
	written, err := os.ReadFile(outPath)
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(written, stdout.Bytes()) {
		t.Fatal("stdout JSON differs from durable ledger")
	}
}

// fak-test:runtime fast est=100ms lane=default
func TestArmbenchComparisonLedgerMissingArtifactWritesNothing(t *testing.T) {
	dir := t.TempDir()
	p := armbench.ExecutionProvenance{
		Redacted: true, Command: []string{"fak", "armbench", "run"}, Worker: "worker-fixture",
		Environment: []armbench.ProvenanceField{{Name: "os", Value: "fixture"}},
		Modules:     []armbench.ProvenanceField{{Name: "fak", Value: "70032d4a"}},
	}
	pBytes, err := json.Marshal(armbench.ComparisonProvenance{A: p, B: p})
	if err != nil {
		t.Fatal(err)
	}
	pPath := filepath.Join(dir, "provenance.json")
	if err := os.WriteFile(pPath, pBytes, 0o600); err != nil {
		t.Fatal(err)
	}
	outPath := filepath.Join(dir, "comparison.json")
	var stdout, stderr bytes.Buffer
	code := runArmbench(&stdout, &stderr, []string{
		"comparison-ledger", "--a", filepath.Join(dir, "missing-a.json"), "--a-sha256", "sha256:" + strings.Repeat("0", 64),
		"--b", filepath.Join(dir, "missing-b.json"), "--b-sha256", "sha256:" + strings.Repeat("0", 64),
		"--provenance", pPath, "--observed-at", "2026-12-02T00:00:00Z", "--out", outPath,
	})
	if code != 3 || !strings.Contains(stderr.String(), armbench.ReasonComparisonArtifactMissing) {
		t.Fatalf("code=%d stderr=%s", code, stderr.String())
	}
	if _, err := os.Stat(outPath); !os.IsNotExist(err) {
		t.Fatalf("refused publication left output: %v", err)
	}
}

// fak-test:runtime fast est=100ms lane=default
func TestArmbenchComparisonLedgerDiffCLI(t *testing.T) {
	dir := t.TempDir()
	writeRun := func(name string, manifest *armbench.Manifest) (string, string) {
		t.Helper()
		run, err := armbench.Execute(context.Background(), manifest, armbench.DemoCorpus(), &armbench.FakeProvider{}, &armbench.FakeGrader{}, armbench.Options{})
		if err != nil {
			t.Fatal(err)
		}
		b, err := armbench.MarshalRun(run)
		if err != nil {
			t.Fatal(err)
		}
		path := filepath.Join(dir, name)
		if err := os.WriteFile(path, b, 0o600); err != nil {
			t.Fatal(err)
		}
		return path, armbenchTestDigest(b)
	}
	base := armbench.DemoManifest()
	aPath, aSHA := writeRun("a.json", base)
	bPath, bSHA := writeRun("b.json", base)
	changedManifest := armbench.DemoManifest()
	changedManifest.Model.Snapshot = "fake-deterministic-v2"
	cPath, cSHA := writeRun("c.json", changedManifest)
	p := armbench.ExecutionProvenance{
		Redacted: true, Command: []string{"fak", "armbench", "run"}, Worker: "worker-fixture",
		Environment: []armbench.ProvenanceField{{Name: "os", Value: "fixture"}},
		Modules:     []armbench.ProvenanceField{{Name: "fak", Value: "70032d4a"}},
	}
	request := func(rightPath, rightSHA string) armbench.ComparisonLedgerRequest {
		return armbench.ComparisonLedgerRequest{
			ObservedAt: "2026-12-02T00:00:00Z",
			A:          armbench.ComparisonArtifactInput{Path: aPath, ExpectedSHA256: aSHA},
			B:          armbench.ComparisonArtifactInput{Path: rightPath, ExpectedSHA256: rightSHA},
			Provenance: armbench.ComparisonProvenance{A: p, B: p},
		}
	}
	prior, err := armbench.BuildComparisonLedger(request(bPath, bSHA))
	if err != nil {
		t.Fatal(err)
	}
	current, err := armbench.BuildComparisonLedger(request(cPath, cSHA))
	if err != nil {
		t.Fatal(err)
	}
	writeLedger := func(name string, ledger *armbench.ComparisonLedger) string {
		t.Helper()
		b, err := armbench.MarshalComparisonLedger(ledger)
		if err != nil {
			t.Fatal(err)
		}
		path := filepath.Join(dir, name)
		if err := os.WriteFile(path, b, 0o600); err != nil {
			t.Fatal(err)
		}
		return path
	}
	var stdout, stderr bytes.Buffer
	code := runArmbench(&stdout, &stderr, []string{
		"comparison-ledger-diff", "--a", writeLedger("prior.json", prior),
		"--b", writeLedger("current.json", current), "--json",
	})
	if code != 0 || !strings.Contains(stdout.String(), armbench.ComparisonLedgerDiffSchema) || !strings.Contains(stdout.String(), armbench.DriftModel) {
		t.Fatalf("code=%d stdout=%s stderr=%s", code, stdout.String(), stderr.String())
	}
}

func armbenchTestDigest(b []byte) string {
	sum := sha256.Sum256(b)
	return "sha256:" + hex.EncodeToString(sum[:])
}

func TestArmbenchCLIEndToEnd(t *testing.T) {
	dir := t.TempDir()
	var out, stderr bytes.Buffer
	if code := runArmbench(&out, &stderr, []string{"emit-demo", "--dir", dir}); code != 0 {
		t.Fatalf("emit-demo code=%d stderr=%s", code, stderr.String())
	}

	manifest := filepath.Join(dir, "manifest.json")
	corpus := filepath.Join(dir, "corpus.json")
	ledger := filepath.Join(dir, "run.json")
	out.Reset()
	stderr.Reset()
	if code := runArmbench(&out, &stderr, []string{
		"run", "--manifest", manifest, "--corpus", corpus, "--out", ledger,
	}); code != 0 {
		t.Fatalf("run code=%d stderr=%s", code, stderr.String())
	}
	if !strings.Contains(out.String(), "baseline") || !strings.Contains(out.String(), "fak-ctxmmu") {
		t.Fatalf("human report omitted required arms:\n%s", out.String())
	}
	b, err := os.ReadFile(ledger)
	if err != nil {
		t.Fatal(err)
	}
	run, err := armbench.UnmarshalRun(b)
	if err != nil {
		t.Fatalf("parse ledger: %v", err)
	}
	if _, err := armbench.Summarize(run); err != nil {
		t.Fatalf("summarize ledger: %v", err)
	}
}

func TestArmbenchCLIRefusesProviderManifestMismatch(t *testing.T) {
	dir := t.TempDir()
	var out, stderr bytes.Buffer
	if code := runArmbench(&out, &stderr, []string{"emit-demo", "--dir", dir}); code != 0 {
		t.Fatal(stderr.String())
	}
	out.Reset()
	stderr.Reset()
	code := runArmbench(&out, &stderr, []string{
		"run",
		"--manifest", filepath.Join(dir, "manifest.json"),
		"--corpus", filepath.Join(dir, "corpus.json"),
		"--out", filepath.Join(dir, "run.json"),
		"--provider", "not-the-manifest-provider",
	})
	if code != 3 || !strings.Contains(stderr.String(), armbench.ReasonIncomparableManifest) {
		t.Fatalf("code=%d stderr=%s", code, stderr.String())
	}
}

func TestArmbenchCLIImporterRequiresExplicitCavemanLicenseReview(t *testing.T) {
	var out, stderr bytes.Buffer
	code := runArmbench(&out, &stderr, []string{
		"import-fixtures",
		"--suite", "caveman",
		"--store", t.TempDir(),
		"--json",
	})
	if code != 3 {
		t.Fatalf("code=%d stdout=%s stderr=%s", code, out.String(), stderr.String())
	}
	if !strings.Contains(stderr.String(), armbench.ReasonFixtureLicenseReview) {
		t.Fatalf("missing refusal reason: %s", stderr.String())
	}
	if !strings.Contains(stderr.String(), armbench.CavemanLicenseReviewToken) {
		t.Fatalf("missing exact revision-bound review token: %s", stderr.String())
	}
}

func TestArmbenchCommittedWitnessMatchesSelfcheck(t *testing.T) {
	res, err := armbench.Selfcheck()
	if err != nil {
		t.Fatal(err)
	}
	got, err := armbench.MarshalSelfcheck(res)
	if err != nil {
		t.Fatal(err)
	}
	want, err := os.ReadFile(filepath.Join("..", "..", "docs", "_witnesses", "armbench-selfcheck-2026-08-13.json"))
	if err != nil {
		t.Fatalf("read committed fake-provider witness: %v", err)
	}
	if !bytes.Equal(got, want) {
		t.Fatal("committed fake-provider witness is stale; regenerate with `fak armbench selfcheck --json`")
	}
}

func TestArmbenchCavemanFactorialSpine(t *testing.T) {
	out := t.TempDir()
	var stdout, stderr bytes.Buffer
	if code := runArmbench(&stdout, &stderr, []string{"caveman-factorial", "--out", out, "--input", filepath.Join("..", "..", "docs", "_witnesses", "armbench-caveman-native", "inputs"), "--pressures", "1,4,12"}); code != 0 {
		t.Fatalf("code=%d stderr=%s", code, stderr.String())
	}
	b, err := os.ReadFile(filepath.Join(out, "manifest.json"))
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Contains(b, []byte(`"schema": "fak-armbench-caveman-factorial/1"`)) {
		t.Fatalf("wrong manifest: %s", b)
	}
}

func TestArmbenchCavemanNativeDryRunNeedsNoCredentials(t *testing.T) {
	t.Setenv("OPENAI_BASE_URL", "")
	t.Setenv("OPENAI_API_KEY", "")
	outDir := t.TempDir()
	input := filepath.Join("..", "..", "docs", "_witnesses", "armbench-caveman-native", "inputs")
	var out, errout bytes.Buffer
	code := runArmbench(&out, &errout, []string{"caveman-native", "--dry-run", "--input", input, "--out", outDir, "--model", "deterministic-fixture", "--label", "replacement-no-spend"})
	if code != 0 {
		t.Fatalf("code=%d stderr=%s", code, errout.String())
	}
	if !strings.Contains(out.String(), `"Identity": "caveman:native:medium"`) {
		t.Fatalf("missing native identity: %s", out.String())
	}
	if _, err := os.Stat(filepath.Join(outDir, "manifest.json")); err != nil {
		t.Fatal(err)
	}
}
