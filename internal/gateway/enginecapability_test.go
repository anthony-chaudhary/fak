package gateway

import (
	"go/parser"
	"go/token"
	"path/filepath"
	"strconv"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/engine/cachecap"
	"github.com/anthony-chaudhary/fak/internal/testenv/repotest"
)

type fakeCapProducer struct{ cc cachecap.CacheCapability }

func (f fakeCapProducer) CacheCapability() cachecap.CacheCapability { return f.cc }

func TestReportEngineCacheCapabilityClosedVocabulary(t *testing.T) {
	for _, v := range cachecap.CacheVerdicts() {
		cc := cachecap.CacheCapability{
			Engine:          "fake-engine",
			Verdict:         v,
			Provenance:      cachecap.ProvenanceProvider,
			Evidence:        "unit-test",
			ColdPathCorrect: true, // so active verdicts are not demoted
		}
		got := ReportEngineCacheCapability(fakeCapProducer{cc})
		if !got.Verdict.Valid() {
			t.Errorf("reported verdict %q is not in the closed vocabulary", got.Verdict)
		}
		if got.Verdict != v {
			t.Errorf("reported verdict = %q, want %q", got.Verdict, v)
		}
		if !got.Valid() {
			t.Errorf("reported capability is not well-formed: %+v", got)
		}
	}
}

func TestReportEngineCacheCapabilityNilProducer(t *testing.T) {
	got := ReportEngineCacheCapability(nil)
	if got.Verdict != cachecap.CacheUnknown {
		t.Errorf("nil producer verdict = %q, want %q", got.Verdict, cachecap.CacheUnknown)
	}
	if got.Provenance != cachecap.ProvenanceKernel {
		t.Errorf("nil producer provenance = %q, want %q", got.Provenance, cachecap.ProvenanceKernel)
	}
	if !got.Valid() {
		t.Errorf("nil producer report is not well-formed: %+v", got)
	}
}

func TestReportEngineCacheCapabilityFailsClosed(t *testing.T) {
	got := ReportEngineCacheCapability(fakeCapProducer{cachecap.CacheCapability{
		Verdict:    "totally-bogus",
		Provenance: "totally-bogus",
	}})
	if got.Verdict != cachecap.CacheUnknown {
		t.Errorf("bogus verdict reported as %q, want %q", got.Verdict, cachecap.CacheUnknown)
	}
	if got.Provenance != cachecap.ProvenanceKernel {
		t.Errorf("bogus provenance reported as %q, want %q", got.Provenance, cachecap.ProvenanceKernel)
	}
}

func TestReportEngineCacheCapabilityColdPathGate(t *testing.T) {
	for _, v := range cachecap.CacheVerdicts() {
		if !v.Active() {
			continue
		}
		unproven := ReportEngineCacheCapability(fakeCapProducer{cachecap.CacheCapability{
			Verdict: v, Provenance: cachecap.ProvenanceKernel, ColdPathCorrect: false,
		}})
		if unproven.Verdict != cachecap.CacheUnknown {
			t.Errorf("active %q without cold-path witness reported as %q, want %q",
				v, unproven.Verdict, cachecap.CacheUnknown)
		}
		proven := ReportEngineCacheCapability(fakeCapProducer{cachecap.CacheCapability{
			Verdict: v, Provenance: cachecap.ProvenanceKernel, ColdPathCorrect: true,
		}})
		if proven.Verdict != v {
			t.Errorf("active %q with cold-path witness reported as %q, want %q",
				v, proven.Verdict, v)
		}
	}
}

func TestReportEngineCacheCapabilityIsWireNeutral(t *testing.T) {
	readPath := filepath.Join(repotest.PackageDir(t), "enginecapability.go")

	fset := token.NewFileSet()
	f, err := parser.ParseFile(fset, readPath, nil, parser.ImportsOnly)
	if err != nil {
		t.Fatalf("parse %s: %v", readPath, err)
	}

	imports := make([]string, 0, len(f.Imports))
	for _, spec := range f.Imports {
		p, err := strconv.Unquote(spec.Path.Value)
		if err != nil {
			t.Fatalf("bad import literal %q: %v", spec.Path.Value, err)
		}
		imports = append(imports, p)
	}

	const contract = "github.com/anthony-chaudhary/fak/internal/engine/cachecap"
	sawContract := false
	for _, p := range imports {
		if p == contract {
			sawContract = true
		}
	}
	if !sawContract {
		t.Errorf("read path does not import the wire-neutral contract %q; imports=%v", contract, imports)
	}

	forbidden := []string{
		"internal/enginecache",
		"internal/vllmcache",
		"internal/sglangcache",
		"internal/llamacache",
	}
	for _, p := range imports {
		for _, bad := range forbidden {
			if strings.Contains(p, bad) {
				t.Errorf("read path imports engine-specific adapter package %q (matched %q) — not wire-neutral", p, bad)
			}
		}
	}
}
