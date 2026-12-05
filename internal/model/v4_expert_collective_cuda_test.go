package model

import (
	"errors"
	"fmt"
	"os"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

const v4CUDACollectiveRequiredEnv = "FAK_V4_CUDA_COLLECTIVE_REQUIRED"

var errV4CollectiveCapacityRefused = errors.New("CAPACITY_REFUSED")

const v4CollectiveBuildFix = "rebuild with FAK_CUDA_NCCL=1 go run ./cmd/fak-dev build-cuda legacy build, then go test -tags cuda,nccl"

func admitV4DeviceCollective(world int) (compute.Backend, error) {
	return admitV4DeviceCollectiveVia(world, compute.Lookup)
}

func admitV4DeviceCollectiveVia(world int, lookup func(string) (compute.Backend, bool)) (compute.Backend, error) {
	if world < 2 {
		return nil, fmt.Errorf("device collective rung needs world >= 2, got %d", world)
	}
	be, ok := lookup("cuda")
	if !ok {
		return nil, fmt.Errorf("%w: no cuda backend registered — internal/compute/cuda.go is //go:build cuda, so an untagged build registers none on ANY node, GPU or not; %s", errV4CollectiveCapacityRefused, v4CollectiveBuildFix)
	}
	init, ok := be.(compute.CollectiveInitializer)
	if !ok {
		return nil, fmt.Errorf("%w: backend %q lacks the CollectiveInitializer seam — InitCollective exists only in internal/compute/cuda_collective.go (//go:build cuda && nccl), so a -tags cuda build WITHOUT nccl cannot express this rung; %s", errV4CollectiveCapacityRefused, be.Name(), v4CollectiveBuildFix)
	}
	if err := init.InitCollective(world); err != nil {
		return nil, fmt.Errorf("%w: world=%d NCCL admission refused: %v", errV4CollectiveCapacityRefused, world, err)
	}
	if !be.Caps().Collective {
		return nil, fmt.Errorf("%w: backend %q did not advertise Caps().Collective after world=%d admission", errV4CollectiveCapacityRefused, be.Name(), world)
	}
	return be, nil
}

type seamlessCUDABackend struct{ compute.Backend }

func (seamlessCUDABackend) Name() string { return "cuda" }

func TestV4DeviceCollectiveAdmissionTypesBuildTagMisses(t *testing.T) {
	for _, tc := range []struct {
		name   string
		lookup func(string) (compute.Backend, bool)
		want   string
	}{
		{
			name:   "untagged build registers no cuda backend",
			lookup: func(string) (compute.Backend, bool) { return nil, false },
			want:   "-tags cuda,nccl",
		},
		{
			name:   "tags cuda without nccl has no CollectiveInitializer",
			lookup: func(string) (compute.Backend, bool) { return seamlessCUDABackend{}, true },
			want:   "-tags cuda,nccl",
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			_, err := admitV4DeviceCollectiveVia(2, tc.lookup)
			if err == nil {
				t.Fatal("admission succeeded without a real device collective")
			}
			if !errors.Is(err, errV4CollectiveCapacityRefused) {
				t.Fatalf("error is not a typed CAPACITY_REFUSED: %v", err)
			}
			if !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("refusal does not name the build fix %q: %v", tc.want, err)
			}
			if !strings.Contains(err.Error(), "build-cuda legacy") {
				t.Fatalf("refusal names the Go tag but not the native NCCL build step, so following it verbatim cannot link: %v", err)
			}
			if strings.Contains(err.Error(), "on this host") {
				t.Fatalf("refusal blames the host for a build-tag miss: %v", err)
			}
		})
	}
}

type refusingCollectiveBackend struct{ compute.Backend }

func (refusingCollectiveBackend) Name() string { return "cuda" }
func (refusingCollectiveBackend) InitCollective(int) error {
	return errors.New("a 1-rank collective is the identity and does not need a device communicator")
}

type silentCollectiveBackend struct{ compute.Backend }

func (silentCollectiveBackend) Name() string             { return "cuda" }
func (silentCollectiveBackend) InitCollective(int) error { return nil }
func (silentCollectiveBackend) Caps() compute.Caps       { return compute.Caps{} }

func TestV4DeviceCollectiveAdmissionTypesHardwareRefusals(t *testing.T) {
	for _, tc := range []struct {
		name   string
		lookup func(string) (compute.Backend, bool)
		want   string
	}{
		{
			name:   "nccl admission refused on a single-GPU node",
			lookup: func(string) (compute.Backend, bool) { return refusingCollectiveBackend{}, true },
			want:   "NCCL admission refused",
		},
		{
			name:   "admitted but never advertised Caps().Collective",
			lookup: func(string) (compute.Backend, bool) { return silentCollectiveBackend{}, true },
			want:   "did not advertise Caps().Collective",
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			_, err := admitV4DeviceCollectiveVia(2, tc.lookup)
			if err == nil {
				t.Fatal("admission succeeded without a real device collective")
			}
			if !errors.Is(err, errV4CollectiveCapacityRefused) {
				t.Fatalf("error is not a typed CAPACITY_REFUSED: %v", err)
			}
			if !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("refusal does not name the hardware miss %q: %v", tc.want, err)
			}
			if strings.Contains(err.Error(), "build-cuda legacy") {
				t.Fatalf("hardware refusal misdirects to the native build recipe: %v", err)
			}
		})
	}
}

func TestV4CollectiveExpertTransportCUDAMultiRank(t *testing.T) {
	const world = 2
	be, err := admitV4DeviceCollective(world)
	if err != nil {
		if errors.Is(err, errV4CollectiveCapacityRefused) {
			if os.Getenv(v4CUDACollectiveRequiredEnv) == "1" {
				t.Fatalf("acceptance run required a real multi-rank device collective: %v", err)
			}
			t.Skipf("%v", err)
		}
		t.Fatal(err)
	}
	if be.Class() != compute.Approx {
		t.Fatalf("device collective backend class = %v, want Approx (a Reference class here means cpu-ref, not a GPU)", be.Class())
	}

	placement, err := NewV4ExpertPlacement(pinnedV4RuntimeConfig(), world, 0)
	if err != nil {
		t.Fatal(err)
	}
	transport, err := newV4CollectiveExpertTransport(be, placement)
	if err != nil {
		t.Fatal(err)
	}
	got, partials, err := transport.Forward(
		map[int][]V4ExpertDispatch{
			0: {{Rank: 0, Expert: 0, Weight: .25}},
			1: {{Rank: 1, Expert: 192, Weight: .5}},
		},
		func(picks []routePick) ([]float32, error) {
			return []float32{float32(picks[0].expert), picks[0].weight}, nil
		},
	)
	if err != nil {
		t.Fatalf("device collective forward: %v", err)
	}
	if partials != world {
		t.Fatalf("device collective partials = %d, want %d", partials, world)
	}
	if len(got) != 2 || got[0] != 192 || got[1] != .75 {
		t.Fatalf("device collective read-back = %v, want [192 0.75] (rank-order sum)", got)
	}
}
