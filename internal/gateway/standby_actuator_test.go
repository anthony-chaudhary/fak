package gateway

import (
	"bufio"
	"context"
	"errors"
	"fmt"
	"net"
	"strings"
	"testing"
	"time"
)

func TestStandbyWakeActuatorStartAndRelease(t *testing.T) {
	ctx := context.Background()
	var seenCmds []string
	now := time.Unix(1000, 0)

	act := NewStandbyWakeActuator([]StandbySlot{
		{
			ID:          "decode-0",
			Role:        RoleDecode,
			Endpoint:    "http://127.0.0.1:8081",
			StandbySock: "/tmp/standby-0.sock",
			KeeperSock:  "/tmp/keeper-0.sock",
		},
		{
			ID:          "decode-1",
			Role:        RoleDecode,
			Endpoint:    "http://127.0.0.1:8082",
			StandbySock: "/tmp/standby-1.sock",
			KeeperSock:  "/tmp/keeper-1.sock",
		},
	}, 2*time.Second)

	act.Now = func() time.Time {
		t := now
		now = now.Add(40 * time.Millisecond)
		return t
	}
	act.DialContext = func(ctx context.Context, network, addr string) (net.Conn, error) {
		client, server := net.Pipe()
		go func() {
			defer server.Close()
			line, err := bufio.NewReader(server).ReadString('\n')
			if err != nil {
				return
			}
			seenCmds = append(seenCmds, strings.TrimSpace(line))
			_, _ = fmt.Fprintf(server, "ready 39.570\n")
		}()
		return client, nil
	}

	if got := act.Available(RoleDecode); got != 2 {
		t.Fatalf("Available = %d, want 2", got)
	}

	specs, err := act.Start(ctx, RoleDecode, 1)
	if err != nil {
		t.Fatalf("Start: %v", err)
	}
	if len(specs) != 1 || specs[0].ID != "decode-0" || specs[0].Endpoint != "http://127.0.0.1:8081" {
		t.Fatalf("specs = %+v, want decode-0", specs)
	}
	if len(seenCmds) != 1 || seenCmds[0] != "restore /tmp/keeper-0.sock" {
		t.Fatalf("seenCmds = %v, want restore /tmp/keeper-0.sock", seenCmds)
	}
	if got := act.Available(RoleDecode); got != 1 {
		t.Fatalf("Available after Start = %d, want 1", got)
	}
	receipts := act.Receipts()
	if len(receipts) != 1 || receipts[0].ReportedMs != 39.570 || receipts[0].WakeLatency != 40*time.Millisecond {
		t.Fatalf("receipts = %+v, want ReportedMs=39.570 WakeLatency=40ms", receipts)
	}

	if !act.ReleaseToStandby("decode-0") {
		t.Fatal("ReleaseToStandby(decode-0) = false, want true")
	}
	if got := act.Available(RoleDecode); got != 2 {
		t.Fatalf("Available after release = %d, want 2", got)
	}
}

func TestStandbyWakeActuatorErrors(t *testing.T) {
	ctx := context.Background()
	act := NewStandbyWakeActuator([]StandbySlot{
		{ID: "decode-0", Role: RoleDecode, StandbySock: "/tmp/s0.sock", KeeperSock: "/tmp/k0.sock"},
	}, time.Second)

	if _, err := act.Start(ctx, RoleDecode, 2); err == nil {
		t.Fatal("Start(2) expected insufficient slots error, got nil")
	}
	if got := act.Available(RoleDecode); got != 1 {
		t.Fatalf("Available = %d, want 1", got)
	}

	act.DialContext = func(ctx context.Context, network, addr string) (net.Conn, error) {
		client, server := net.Pipe()
		go func() {
			defer server.Close()
			_, _ = bufio.NewReader(server).ReadString('\n')
			_, _ = fmt.Fprintf(server, "error boom\n")
		}()
		return client, nil
	}
	if _, err := act.Start(ctx, RoleDecode, 1); err == nil {
		t.Fatal("Start(1) expected bad ack error, got nil")
	}
	if got := act.Available(RoleDecode); got != 1 {
		t.Fatalf("Available after failed wake = %d, want 1", got)
	}

	act.DialContext = func(ctx context.Context, network, addr string) (net.Conn, error) {
		return nil, errors.New("dial refused")
	}
	if _, err := act.Start(ctx, RoleDecode, 1); err == nil {
		t.Fatal("Start(1) expected dial error, got nil")
	}
}

func TestServingAutoscalerZeroToOneImmediateStandbyWake(t *testing.T) {
	ctx := context.Background()
	m := NewFleetMembership(MembershipConfig{Probe: func(context.Context, WorkerSpec) bool { return true }})
	mustAdd(t, m, WorkerSpec{ID: "decode-0", Role: RoleDecode, Engine: EngineNative})
	m.ProbeOnce(ctx)

	act := NewStandbyWakeActuator([]StandbySlot{
		{ID: "decode-1", Role: RoleDecode, Endpoint: "http://127.0.0.1:8082", StandbySock: "/tmp/s1.sock", KeeperSock: "/tmp/k1.sock"},
		{ID: "decode-2", Role: RoleDecode, Endpoint: "http://127.0.0.1:8083", StandbySock: "/tmp/s2.sock", KeeperSock: "/tmp/k2.sock"},
	}, time.Second)
	act.DialContext = func(ctx context.Context, network, addr string) (net.Conn, error) {
		client, server := net.Pipe()
		go func() {
			defer server.Close()
			_, _ = bufio.NewReader(server).ReadString('\n')
			_, _ = fmt.Fprintf(server, "ready 38.500\n")
		}()
		return client, nil
	}

	a := NewServingAutoscaler(m, act, ServingAutoscalerConfig{
		Mode:            ScaleModeNative,
		Cooldown:        30 * time.Second,
		HysteresisTicks: 3,
		Decode: PoolObjective{
			MinReplicas:        0,
			MaxReplicas:        4,
			ScaleStep:          1,
			QueueHigh:          4,
			QueueLow:           0,
			ZeroToOneImmediate: true,
		},
	})

	t0 := time.Unix(1000, 0)
	for i := 0; i < 3; i++ {
		ds, err := a.Reconcile(ctx, t0.Add(time.Duration(i)*time.Second), ServingSignals{
			Decode: PoolSignals{QueueDepth: 0},
		})
		if err != nil {
			t.Fatalf("drain Reconcile[%d]: %v", i, err)
		}
		if i == 2 && ds[1].Action != ScaleActionScaleDown {
			t.Fatalf("tick 2 action = %s, want scale_down", ds[1].Action)
		}
	}
	if got := a.activeReplicas(RoleDecode); got != 0 {
		t.Fatalf("activeReplicas after drain = %d, want 0", got)
	}

	ds, err := a.Reconcile(ctx, t0.Add(5*time.Second), ServingSignals{
		Decode: PoolSignals{QueueDepth: 1},
	})
	if err != nil {
		t.Fatalf("wake Reconcile: %v", err)
	}
	if ds[1].Action != ScaleActionScaleUp || ds[1].Reason != "zero_to_one_wake" || ds[1].AppliedReplicas != 1 {
		t.Fatalf("wake decision = %+v, want immediate zero_to_one_wake to 1", ds[1])
	}
}
