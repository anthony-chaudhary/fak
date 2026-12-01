package main

import (
	"bytes"
	"errors"
	"io"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/agent"
	fakmodel "github.com/anthony-chaudhary/fak/internal/model"
)

func servePDNCPUMoETestSpill(t *testing.T, n int) fakmodel.ExpertSpillPlacement {
	t.Helper()
	p, err := fakmodel.NewGradedExpertSpillPlacement([]int{0, 1, 2}, []int64{1 << 20, 1 << 20, 1 << 20}, 0, 1<<40, n)
	if err != nil {
		t.Fatalf("placement: %v", err)
	}
	return p
}

func servePDNCPUMoEEnv(kv map[string]string) func(string) string {
	return func(k string) string { return kv[k] }
}

// TestServeApplyNCPUMoEPlacementSelectsHostGEMV: the packed host GEMV is opt-in. By default a
// graded spill keeps the bit-exact transient upload; FAK_NCPUMOE_HOST_GEMV=on selects host compute
// for spilled layers, and a zero-layer spill host-computes nothing even when opted in.
func TestServeApplyNCPUMoEPlacementSelectsHostGEMV(t *testing.T) {
	spill := servePDNCPUMoETestSpill(t, 1)
	for _, v := range []string{"", "off", "0", "false", "bogus"} {
		m := &fakmodel.Model{}
		serveApplyNCPUMoEPlacement(m, spill, servePDNCPUMoEEnv(map[string]string{serveNCPUMoEHostGEMVEnv: v}))
		if w := m.HostExpertPackedWorkers(); w != 0 {
			t.Fatalf("%s=%q selected %d host GEMV workers, want 0 (opt-in only)", serveNCPUMoEHostGEMVEnv, v, w)
		}
	}
	for _, v := range []string{"1", "on", "TRUE"} {
		m := &fakmodel.Model{}
		serveApplyNCPUMoEPlacement(m, spill, servePDNCPUMoEEnv(map[string]string{serveNCPUMoEHostGEMVEnv: v}))
		if m.HostExpertPackedWorkers() <= 0 {
			t.Fatalf("%s=%q left the packed host GEMV off for a 1-layer spill", serveNCPUMoEHostGEMVEnv, v)
		}
	}
	none := &fakmodel.Model{}
	serveApplyNCPUMoEPlacement(none, servePDNCPUMoETestSpill(t, 0), servePDNCPUMoEEnv(map[string]string{serveNCPUMoEHostGEMVEnv: "on"}))
	if w := none.HostExpertPackedWorkers(); w != 0 {
		t.Fatalf("zero-layer spill selected %d host GEMV workers, want 0", w)
	}
}

// TestServePDSessionPlacementAppliesGrade: every P/D session gets the plan the load was sized for, so
// its ring budget equals the tier's declared device ring.
func TestServePDSessionPlacementAppliesGrade(t *testing.T) {
	if servePDSessionPlacement(nil) != nil {
		t.Fatal("no grade must add no session hook work")
	}
	p := servePDNCPUMoETestSpill(t, 1)
	sess := &fakmodel.Session{}
	servePDSessionPlacement(&p)(sess)
	if sess.ExpertRingBytes != p.RingBytes || sess.ExpertSpillLayers != 1 || !sess.CPUOffloadExperts {
		t.Fatalf("session = ring %d spill %d offload %v, want ring %d spill 1 offload true", sess.ExpertRingBytes, sess.ExpertSpillLayers, sess.CPUOffloadExperts, p.RingBytes)
	}
}

// TestServePDNCPUMoEPreflightRefusesWithoutQ4K: a P/D grade needs the q4k arm; off/unset is a no-op.
func TestServePDNCPUMoEPreflightRefusesWithoutQ4K(t *testing.T) {
	auto := servePDNCPUMoEEnv(map[string]string{agent.ExpertSpillEnv: "auto"})
	if err := servePDNCPUMoEPreflight(false, auto); !errors.Is(err, errServePDNCPUMoENeedsQ4K) {
		t.Fatalf("grade without --q4k: err = %v, want errServePDNCPUMoENeedsQ4K", err)
	}
	if err := servePDNCPUMoEPreflight(true, auto); err != nil {
		t.Fatalf("grade with --q4k refused: %v", err)
	}
	if err := servePDNCPUMoEPreflight(false, servePDNCPUMoEEnv(map[string]string{agent.ExpertSpillEnv: "off"})); err != nil {
		t.Fatalf("off grade refused: %v", err)
	}
}

// TestServePDNCPUMoEFlagRefusesBeforeLoad: the P/D flag is the strict door - a bad grade, or a grade
// without --q4k, exits 2 before any model load.
func TestServePDNCPUMoEFlagRefusesBeforeLoad(t *testing.T) {
	t.Setenv(agent.ExpertSpillEnv, "")
	t.Setenv("FAK_Q4K", "")
	base := []string{"--role", "prefill", "--gguf", "missing.gguf", "--listen", "127.0.0.1:1"}
	for _, tc := range []struct{ grade, want string }{{"bogus", "n-cpu-moe"}, {"auto", "needs --q4k"}} {
		var stderr bytes.Buffer
		if rc := runServePD(io.Discard, &stderr, append(append([]string(nil), base...), "--n-cpu-moe", tc.grade)); rc != 2 {
			t.Fatalf("--n-cpu-moe %s: rc = %d, want 2 (stderr %q)", tc.grade, rc, stderr.String())
		}
		if !strings.Contains(stderr.String(), tc.want) {
			t.Fatalf("--n-cpu-moe %s: stderr %q lacks %q", tc.grade, stderr.String(), tc.want)
		}
	}
}
