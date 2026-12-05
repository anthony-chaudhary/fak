package model

import (
	"bytes"
	"encoding/json"
	"net"
	"os"
	"os/exec"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"
)

func runAcrossWorkers(t *testing.T, ids []int, stages []PipelineStage) [][]float32 {
	t.Helper()
	if len(stages) < 2 {
		t.Fatalf("runAcrossWorkers needs >=2 stages, got %d", len(stages))
	}
	workers := stages[1:]

	lns := make([]net.Listener, len(workers))
	for i := range workers {
		ln, err := net.Listen("tcp", "127.0.0.1:0")
		if err != nil {
			t.Fatalf("listen worker %d: %v", i, err)
		}
		defer ln.Close()
		lns[i] = ln
	}

	var wg sync.WaitGroup
	werr := make(chan error, len(workers))
	for i := range workers {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			connUp, aerr := lns[i].Accept()
			if aerr != nil {
				werr <- aerr
				return
			}
			defer connUp.Close()
			var downstream StageTransport
			if i < len(workers)-1 {
				connDown, derr := net.Dial("tcp", lns[i+1].Addr().String())
				if derr != nil {
					werr <- derr
					return
				}
				defer connDown.Close()
				downstream = NewTCPTransport(connDown)
			}
			werr <- ServeBand(connUp, workers[i], downstream)
		}(i)
	}

	conn, err := net.Dial("tcp", lns[0].Addr().String())
	if err != nil {
		t.Fatalf("dial first worker: %v", err)
	}
	logits, err := RunPipelineAcrossWorkers(ids, stages[0], NewTCPTransport(conn))
	if err != nil {
		conn.Close()
		wg.Wait()
		t.Fatalf("RunPipelineAcrossWorkers: %v", err)
	}
	conn.Close()
	wg.Wait()
	close(werr)
	for e := range werr {
		if e != nil {
			t.Errorf("worker serve loop error: %v", e)
		}
	}
	return logits
}

func assertLogitsBitExact(t *testing.T, got, want [][]float32) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("logits seq = %d, monolithic = %d", len(got), len(want))
	}
	var maxAbs float32
	for r := range got {
		if len(got[r]) != len(want[r]) {
			t.Fatalf("logits[%d] len = %d, monolithic = %d", r, len(got[r]), len(want[r]))
		}
		for i := range got[r] {
			d := got[r][i] - want[r][i]
			if d < 0 {
				d = -d
			}
			if d > maxAbs {
				maxAbs = d
			}
		}
	}
	if maxAbs != 0 {
		t.Fatalf("across-worker pipeline logits differ from monolithic: max|delta|=%.3e (want bit-exact 0)", maxAbs)
	}
}

func TestServeBandWorkerPipelineMatchesMonolithic(t *testing.T) {
	dir, cfg := writeTinyGLMDsaShardedSafetensorsDirN(
		t, "BF16", 3, []string{"full", "shared", "full"}, false, true, true, true)

	monoAct := mono(t, dir, cfg).Forward([]int{3, 1, 4, 1, 5})

	stageA, err := LoadSafetensorsQuantDir(dir, cfg, WithLayerWindow(0, 2))
	if err != nil {
		t.Fatalf("stage A load: %v", err)
	}
	stageB, err := LoadSafetensorsQuantDir(dir, cfg, WithLayerWindow(2, 3))
	if err != nil {
		t.Fatalf("stage B load: %v", err)
	}
	assertNoLayerTensors(t, "driver stage A", stageA, 2)
	assertNoLayerTensors(t, "worker stage B", stageB, 0, 1)
	if !hasAnyLayerTensor(stageB, 2) {
		t.Fatalf("worker stage B [2,3) is missing layer 2 weights; nothing to run")
	}

	logits := runAcrossWorkers(t, []int{3, 1, 4, 1, 5}, []PipelineStage{
		{Spec: StageSpec{Lo: 0, Hi: 2, First: true}, Model: stageA},
		{Spec: StageSpec{Lo: 2, Hi: 3, Last: true}, Model: stageB},
	})
	assertLogitsBitExact(t, logits, monoAct.Logits)
}

func TestNetworkStageTransportWorkerProcessGenerateMatchesSession(t *testing.T) {
	dir, cfg := writeTinyGLMDsaShardedSafetensorsDirN(
		t, "BF16", 3, []string{"full", "shared", "full"}, false, true, true, true)

	mono, err := LoadSafetensorsQuantDir(dir, cfg)
	if err != nil {
		t.Fatalf("monolithic load: %v", err)
	}
	stageA, err := LoadSafetensorsQuantDir(dir, cfg, WithLayerWindow(0, 2))
	if err != nil {
		t.Fatalf("stage A load: %v", err)
	}
	assertNoLayerTensors(t, "driver stage A", stageA, 2)

	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("listen worker: %v", err)
	}
	defer ln.Close()
	if tl, ok := ln.(*net.TCPListener); ok {
		if err := tl.SetDeadline(time.Now().Add(10 * time.Second)); err != nil {
			t.Fatalf("set accept deadline: %v", err)
		}
	}

	cfgJSON, err := json.Marshal(cfg)
	if err != nil {
		t.Fatalf("marshal cfg: %v", err)
	}
	exe, err := os.Executable()
	if err != nil {
		t.Fatalf("resolve test executable: %v", err)
	}
	cmd := exec.Command(exe, "-test.run=^TestNetworkStageTransportWorkerProcess$", "-test.v")
	cmd.Env = append(os.Environ(),
		"FAK_PP_WORKER_PROCESS=1",
		"FAK_PP_ADDR="+ln.Addr().String(),
		"FAK_PP_DIR="+dir,
		"FAK_PP_CFG="+string(cfgJSON),
		"FAK_PP_LO=2",
		"FAK_PP_HI=3",
		"FAK_PP_LAST=1",
		"FAK_PP_ABSENT_LAYERS=0,1",
	)
	var childLog bytes.Buffer
	cmd.Stdout = &childLog
	cmd.Stderr = &childLog
	if err := cmd.Start(); err != nil {
		t.Fatalf("start worker process: %v", err)
	}

	conn, err := ln.Accept()
	if err != nil {
		_ = cmd.Process.Kill()
		_ = cmd.Wait()
		t.Fatalf("accept worker process: %v\n%s", err, childLog.String())
	}

	prompt := []int{3, 1, 4, 1}
	const nGen = 6
	want := mono.NewSession().Generate(prompt, nGen)
	got := make([]int, 0, nGen)
	ids := append([]int(nil), prompt...)
	transport := NewTCPTransport(conn)
	for len(got) < nGen {
		logits, err := RunPipelineAcrossWorkers(ids, PipelineStage{
			Spec:  StageSpec{Lo: 0, Hi: 2, First: true},
			Model: stageA,
		}, transport)
		if err != nil {
			conn.Close()
			_ = cmd.Wait()
			t.Fatalf("RunPipelineAcrossWorkers: %v\n%s", err, childLog.String())
		}
		if len(logits) == 0 || len(logits[len(logits)-1]) == 0 {
			conn.Close()
			_ = cmd.Wait()
			t.Fatalf("network pipeline produced empty logits\n%s", childLog.String())
		}
		next := argmaxF32(logits[len(logits)-1])
		got = append(got, next)
		if cfg.IsEOS(next) {
			break
		}
		ids = append(ids, next)
	}
	conn.Close()
	if err := cmd.Wait(); err != nil {
		t.Fatalf("worker process failed: %v\n%s", err, childLog.String())
	}
	if len(got) != len(want) {
		t.Fatalf("network worker-process generation length = %d, monolithic = %d: got=%v want=%v", len(got), len(want), got, want)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("network worker-process generation diverged at token %d: got=%v want=%v", i, got, want)
		}
	}
}

func TestNetworkStageTransportWorkerProcess(t *testing.T) {
	if os.Getenv("FAK_PP_WORKER_PROCESS") != "1" {
		return
	}
	var cfg Config
	if err := json.Unmarshal([]byte(os.Getenv("FAK_PP_CFG")), &cfg); err != nil {
		t.Fatalf("unmarshal cfg: %v", err)
	}
	lo := atoiEnv(t, "FAK_PP_LO")
	hi := atoiEnv(t, "FAK_PP_HI")
	stage, err := LoadSafetensorsQuantDir(os.Getenv("FAK_PP_DIR"), cfg, WithLayerWindow(lo, hi))
	if err != nil {
		t.Fatalf("worker load [%d,%d): %v", lo, hi, err)
	}
	for _, layer := range csvIntsEnv(t, "FAK_PP_ABSENT_LAYERS") {
		if hasAnyLayerTensor(stage, layer) {
			t.Fatalf("worker [%d,%d) holds out-of-band layer %d weights", lo, hi, layer)
		}
	}
	if !hasAnyLayerTensor(stage, lo) {
		t.Fatalf("worker [%d,%d) is missing its first band layer %d weights", lo, hi, lo)
	}
	conn, err := net.Dial("tcp", os.Getenv("FAK_PP_ADDR"))
	if err != nil {
		t.Fatalf("worker dial: %v", err)
	}
	defer conn.Close()
	if err := ServeBand(conn, PipelineStage{
		Spec:  StageSpec{Lo: lo, Hi: hi, Last: os.Getenv("FAK_PP_LAST") == "1"},
		Model: stage,
	}, nil); err != nil {
		t.Fatalf("ServeBand: %v", err)
	}
}

func atoiEnv(t *testing.T, name string) int {
	t.Helper()
	v, err := strconv.Atoi(os.Getenv(name))
	if err != nil {
		t.Fatalf("%s parse: %v", name, err)
	}
	return v
}

func csvIntsEnv(t *testing.T, name string) []int {
	t.Helper()
	raw := os.Getenv(name)
	if raw == "" {
		return nil
	}
	parts := strings.Split(raw, ",")
	out := make([]int, 0, len(parts))
	for _, p := range parts {
		v, err := strconv.Atoi(p)
		if err != nil {
			t.Fatalf("%s parse %q: %v", name, p, err)
		}
		out = append(out, v)
	}
	return out
}

func TestServeBandThreeStageWorkerPipelineMatchesMonolithic(t *testing.T) {
	dir, cfg := writeTinyGLMDsaShardedSafetensorsDirN(
		t, "BF16", 5, []string{"full", "shared", "full", "shared", "full"}, false, true, true, true)
	if cfg.NumLayers != 5 {
		t.Fatalf("fixture NumLayers = %d, test assumes 5", cfg.NumLayers)
	}

	ids := []int{3, 1, 4, 1, 5}
	monoAct := mono(t, dir, cfg).Forward(ids)

	s0, err := LoadSafetensorsQuantDir(dir, cfg, WithLayerWindow(0, 2))
	if err != nil {
		t.Fatalf("stage 0 load: %v", err)
	}
	s1, err := LoadSafetensorsQuantDir(dir, cfg, WithLayerWindow(2, 4))
	if err != nil {
		t.Fatalf("stage 1 load: %v", err)
	}
	s2, err := LoadSafetensorsQuantDir(dir, cfg, WithLayerWindow(4, 5))
	if err != nil {
		t.Fatalf("stage 2 load: %v", err)
	}
	assertNoLayerTensors(t, "interior stage 1", s1, 0, 1, 4)
	if !hasAnyLayerTensor(s1, 2) || !hasAnyLayerTensor(s1, 3) {
		t.Fatalf("interior stage 1 [2,4) is missing its band weights; nothing to run")
	}

	logits := runAcrossWorkers(t, ids, []PipelineStage{
		{Spec: StageSpec{Lo: 0, Hi: 2, First: true}, Model: s0},
		{Spec: StageSpec{Lo: 2, Hi: 4}, Model: s1},
		{Spec: StageSpec{Lo: 4, Hi: 5, Last: true}, Model: s2},
	})
	assertLogitsBitExact(t, logits, monoAct.Logits)
}

func TestServeBandRejectsMisroutedFrame(t *testing.T) {
	dir, cfg := writeTinyGLMDsaShardedSafetensorsDirN(
		t, "BF16", 3, []string{"full", "shared", "full"}, false, true, true, true)
	stageB, err := LoadSafetensorsQuantDir(dir, cfg, WithLayerWindow(2, 3))
	if err != nil {
		t.Fatalf("stage B load: %v", err)
	}

	srv, cli := net.Pipe()
	done := make(chan error, 1)
	go func() {
		done <- ServeBand(srv, PipelineStage{Spec: StageSpec{Lo: 2, Hi: 3, Last: true}, Model: stageB}, nil)
	}()

	bad, err := MarshalHidden([][]float32{make([]float32, cfg.HiddenSize)}, 0)
	if err != nil {
		t.Fatalf("MarshalHidden: %v", err)
	}
	if err := writeFrame(cli, bad); err != nil {
		t.Fatalf("writeFrame: %v", err)
	}
	cli.Close()

	werr := <-done
	if werr == nil {
		t.Fatal("ServeBand accepted a frame resuming at the wrong layer; want a fail-closed rejection")
	}
}
