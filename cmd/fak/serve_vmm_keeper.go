package main

import (
	"bufio"
	"bytes"
	"context"
	"flag"
	"fmt"
	"io"
	"net"
	"os"
	"os/signal"
	"strings"
	"sync"
	"syscall"
	"time"

	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/internal/compute"
	"github.com/anthony-chaudhary/fak/internal/ggufload"
)

type swappableInkling2Planner struct {
	mu    sync.RWMutex
	inner agent.Planner
}

func (s *swappableInkling2Planner) Set(p agent.Planner) {
	s.mu.Lock()
	s.inner = p
	s.mu.Unlock()
}

func (s *swappableInkling2Planner) Complete(ctx context.Context, messages []agent.Message, tools []agent.ToolDef, opts ...agent.SampleOpt) (*agent.Completion, error) {
	s.mu.RLock()
	p := s.inner
	s.mu.RUnlock()
	if p == nil {
		return nil, fmt.Errorf("standby planner not yet attached")
	}
	return p.Complete(ctx, messages, tools, opts...)
}

func (s *swappableInkling2Planner) Model() string {
	s.mu.RLock()
	p := s.inner
	s.mu.RUnlock()
	if p == nil {
		return ""
	}
	return p.Model()
}

func (s *swappableInkling2Planner) StreamingSupported() bool {
	s.mu.RLock()
	p := s.inner
	s.mu.RUnlock()
	if sp, ok := p.(agent.StreamingPlanner); ok {
		return sp.StreamingSupported()
	}
	return false
}

func (s *swappableInkling2Planner) CompleteStream(ctx context.Context, sink agent.StreamSink, messages []agent.Message, tools []agent.ToolDef, opts ...agent.SampleOpt) (*agent.Completion, error) {
	s.mu.RLock()
	p := s.inner
	s.mu.RUnlock()
	if p == nil {
		return nil, fmt.Errorf("standby planner not yet attached")
	}
	if sp, ok := p.(agent.StreamingPlanner); ok {
		return sp.CompleteStream(ctx, sink, messages, tools, opts...)
	}
	return nil, agent.ErrStreamingUnsupported
}

func runServeWeightKeeper(stdout, stderr io.Writer, argv []string) int {
	fs := flag.NewFlagSet("serve weight-keeper", flag.ContinueOnError)
	fs.SetOutput(stderr)
	ggufPath := fs.String("gguf", "", "path to inkling2 GGUF")
	sockPath := fs.String("sock", "/tmp/fak-weight-keeper.sock", "unix socket path")
	backendName := fs.String("backend", "cuda", "compute backend")
	if err := fs.Parse(argv); err != nil {
		return 2
	}
	if strings.TrimSpace(*ggufPath) == "" {
		fmt.Fprintln(stderr, "fak serve weight-keeper: --gguf is required")
		return 2
	}
	if *backendName == "cuda" {
		compute.StartBackendInit()
	}
	be, ok := compute.Lookup(*backendName)
	if !ok || be == nil {
		fmt.Fprintf(stderr, "fak serve weight-keeper: backend %s unavailable\n", *backendName)
		return 1
	}
	t0 := time.Now()
	m, exportFD, _, slabBytes, manifest, err := ggufload.OpenInkling2LoopDeviceToVMMSlab(*ggufPath, be)
	if err != nil {
		fmt.Fprintf(stderr, "fak serve weight-keeper: load slab: %v\n", err)
		return 1
	}
	defer m.Close()
	defer os.NewFile(uintptr(exportFD), "vmm-export-fd").Close()

	var manifestBuf bytes.Buffer
	if err := manifest.Encode(&manifestBuf); err != nil {
		fmt.Fprintf(stderr, "fak serve weight-keeper: encode manifest: %v\n", err)
		return 1
	}
	manifestBytes := manifestBuf.Bytes()

	_ = os.Remove(*sockPath)
	ln, err := net.ListenUnix("unix", &net.UnixAddr{Name: *sockPath, Net: "unix"})
	if err != nil {
		fmt.Fprintf(stderr, "fak serve weight-keeper: listen %s: %v\n", *sockPath, err)
		return 1
	}
	defer func() {
		ln.Close()
		_ = os.Remove(*sockPath)
	}()

	fmt.Fprintf(stdout, "weight-keeper ready: sock=%s slab_bytes=%d tensors=%d host_experts=%d full_layers=%d/%d lru=%v manifest_bytes=%d load_ms=%.1f\n",
		*sockPath, slabBytes, len(manifest.DeviceEntries), len(manifest.HostExperts), manifest.FullLayers, manifest.HP.Layers, manifest.LRUEnabled, len(manifestBytes), time.Since(t0).Seconds()*1000)

	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	go func() {
		<-ctx.Done()
		ln.Close()
	}()

	for {
		conn, err := ln.AcceptUnix()
		if err != nil {
			if ctx.Err() != nil {
				return 0
			}
			continue
		}
		go func(c *net.UnixConn) {
			defer c.Close()
			if err := compute.SendVMMSlabFD(c, exportFD, manifestBytes); err != nil {
				fmt.Fprintf(stderr, "fak serve weight-keeper: send fd: %v\n", err)
			}
		}(conn)
	}
}

func LoadModelFromWeightKeeper(sockPath, ggufPath string, be compute.Backend) (*ggufload.LoadedSlabModel, *ggufload.GGUFTensorSlabManifest, error) {
	conn, err := net.DialTimeout("unix", sockPath, 5*time.Second)
	if err != nil {
		return nil, nil, err
	}
	uconn, ok := conn.(*net.UnixConn)
	if !ok {
		conn.Close()
		return nil, nil, fmt.Errorf("weight-keeper: expected unix conn")
	}
	defer uconn.Close()
	fd, meta, err := compute.RecvVMMSlabFD(uconn)
	if err != nil {
		return nil, nil, err
	}
	defer os.NewFile(uintptr(fd), "vmm-import-fd").Close()
	manifest, err := ggufload.DecodeTensorSlabManifest(bytes.NewReader(meta))
	if err != nil || manifest.SlabBytes == 0 {
		ink2Manifest, ierr := ggufload.DecodeInkling2SlabManifest(bytes.NewReader(meta))
		if ierr != nil {
			if err != nil {
				return nil, nil, err
			}
			return nil, nil, ierr
		}
		manifest = ink2Manifest.ToGeneric()
	}
	loaded, err := ggufload.AttachModelFromVMMSlab(be, fd, ggufPath, manifest)
	if err != nil {
		return nil, nil, err
	}
	return loaded, manifest, nil
}

func loadInkling2FromWeightKeeper(sockPath, ggufPath string, be compute.Backend) (*ggufload.Inkling2LoopModel, *ggufload.Inkling2SlabManifest, error) {
	loaded, manifest, err := LoadModelFromWeightKeeper(sockPath, ggufPath, be)
	if err != nil {
		return nil, nil, err
	}
	if loaded.Inkling2 == nil {
		_ = loaded.Close()
		return nil, nil, fmt.Errorf("weight-keeper: loaded model %q (%s) is not inkling2", manifest.ModelFamily, manifest.Arch)
	}
	return loaded.Inkling2, manifest.ToInkling2(), nil
}

func prewarmInkling2StandbyHostExperts(ggufPath string, be compute.Backend, stderr io.Writer) {
	if ggufPath == "" || be == nil || be.Name() != "cuda" {
		return
	}
	if err := ggufload.PrewarmInkling2StandbyHostExperts(ggufPath, be); err != nil {
		fmt.Fprintf(stderr, "fak serve: warm-standby host-expert prewarm skipped (%v)\n", err)
	}
}

func waitForWarmStandbyTrigger(standbySock string, stderr io.Writer) (net.Conn, time.Time, error) {
	_ = os.Remove(standbySock)
	ln, err := net.Listen("unix", standbySock)
	if err != nil {
		return nil, time.Time{}, err
	}
	defer func() {
		ln.Close()
		_ = os.Remove(standbySock)
	}()
	fmt.Fprintf(stderr, "fak serve: warm-standby listening on %s\n", standbySock)
	conn, err := ln.Accept()
	if err != nil {
		return nil, time.Time{}, err
	}
	line, err := bufio.NewReader(conn).ReadString('\n')
	if err != nil && len(line) == 0 {
		conn.Close()
		return nil, time.Time{}, err
	}
	tRestore := time.Now()
	fields := strings.Fields(strings.TrimSpace(line))
	if len(fields) >= 2 && fields[0] == "restore" {
		_ = os.Setenv("FAK_WEIGHT_KEEPER_SOCK", fields[1])
	}
	return conn, tRestore, nil
}

func notifyWarmStandbyReady(conn net.Conn, addr string, tRestore time.Time) {
	if conn == nil {
		return
	}
	defer conn.Close()
	deadline := time.Now().Add(5 * time.Second)
	for time.Now().Before(deadline) {
		c, err := net.DialTimeout("tcp", addr, 5*time.Millisecond)
		if err == nil {
			c.Close()
			break
		}
		time.Sleep(500 * time.Microsecond)
	}
	fmt.Fprintf(conn, "ready %.3f\n", time.Since(tRestore).Seconds()*1000)
}
