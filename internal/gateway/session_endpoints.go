package gateway

import (
	"time"

	"github.com/anthony-chaudhary/fak/internal/guardvars"
)

// SessionEndpoints is the accounts + nodes a live guarded session is using.
type SessionEndpoints struct {
	Accounts []SessionAccount `json:"accounts,omitempty"`
	Nodes    []SessionNode    `json:"nodes,omitempty"`
}

type SessionAccount struct {
	Name        string `json:"name"`
	Email       string `json:"email,omitempty"`
	Active      bool   `json:"active,omitempty"`
	Walled      bool   `json:"walled,omitempty"`
	CanServe    bool   `json:"can_serve"`
	LoginStatus string `json:"login_status,omitempty"`
}

type SessionNode struct {
	Role   string `json:"role"` // "kernel" | "serving"
	ID     string `json:"id"`   // host / endpoint / "in-kernel"
	Kind   string `json:"kind"` // "host" | "proxy" | "remote-serve" | "local-server" | "in-kernel"
	Detail string `json:"detail,omitempty"`
}

func (s *Server) SetSessionEndpointsProvider(fn func() SessionEndpoints) {
	if s == nil {
		return
	}
	s.endpointsMu.Lock()
	s.endpointsProvider = fn
	s.endpointsMu.Unlock()
}

func (s *Server) sessionEndpoints() (SessionEndpoints, bool) {
	if s == nil {
		return SessionEndpoints{}, false
	}
	s.endpointsMu.Lock()
	fn := s.endpointsProvider
	s.endpointsMu.Unlock()
	if fn == nil {
		return SessionEndpoints{}, false
	}
	ep := fn()
	if len(ep.Accounts) == 0 && len(ep.Nodes) == 0 {
		return SessionEndpoints{}, false
	}
	return ep, true
}

type SessionHarness struct {
	Samples            int     `json:"samples"`
	ElapsedSeconds     float64 `json:"elapsed_seconds,omitempty"`
	KernelCPUSeconds   float64 `json:"kernel_cpu_seconds,omitempty"`
	KernelCPUPercent   float64 `json:"kernel_cpu_percent,omitempty"`
	KernelRSSBytes     uint64  `json:"kernel_rss_bytes,omitempty"`
	KernelIOReadBytes  uint64  `json:"kernel_io_read_bytes,omitempty"`
	KernelIOWriteBytes uint64  `json:"kernel_io_write_bytes,omitempty"`
	NetRxBytes         uint64  `json:"net_rx_bytes,omitempty"`
	NetTxBytes         uint64  `json:"net_tx_bytes,omitempty"`
	GoroutinesPeak     int     `json:"goroutines_peak,omitempty"`
	GoHeapSysBytes     uint64  `json:"go_heap_sys_bytes,omitempty"`
	GPUVRAMUsedBytes   uint64  `json:"gpu_vram_used_bytes,omitempty"`
	GPUVRAMTotalBytes  uint64  `json:"gpu_vram_total_bytes,omitempty"`
	HaveGPU            bool    `json:"have_gpu,omitempty"`
}

type SessionHarnessObservation struct {
	Snapshot     SessionHarness
	Availability guardvars.Availability
	ObservedAt   time.Time
	Revision     string
}

func (s *Server) SetSessionHarnessProvider(fn func() SessionHarness) {
	if s == nil {
		return
	}
	s.harnessSnapshotMu.Lock()
	if fn == nil {
		s.harnessSnapshotProvider = nil
	} else {
		s.harnessSnapshotProvider = func() SessionHarnessObservation {
			snapshot := fn()
			availability := guardvars.AvailabilityObserved
			if snapshot.Samples <= 0 {
				availability = guardvars.AvailabilityEmpty
			}
			return SessionHarnessObservation{
				Snapshot:     snapshot,
				Availability: availability,
			}
		}
	}
	s.harnessSnapshotMu.Unlock()
}

func (s *Server) SetSessionHarnessObservationProvider(fn func() SessionHarnessObservation) {
	if s == nil {
		return
	}
	s.harnessSnapshotMu.Lock()
	s.harnessSnapshotProvider = fn
	s.harnessSnapshotMu.Unlock()
}

func (s *Server) sessionHarnessObservation() (SessionHarnessObservation, bool) {
	if s == nil {
		return SessionHarnessObservation{}, false
	}
	s.harnessSnapshotMu.Lock()
	fn := s.harnessSnapshotProvider
	s.harnessSnapshotMu.Unlock()
	if fn == nil {
		return SessionHarnessObservation{}, false
	}
	return fn(), true
}

func (s *Server) sessionHarness() (SessionHarness, bool) {
	observation, ok := s.sessionHarnessObservation()
	if !ok {
		return SessionHarness{}, false
	}
	availability := observation.Availability
	if availability == "" {
		availability = guardvars.AvailabilityObserved
		if observation.Snapshot.Samples <= 0 {
			availability = guardvars.AvailabilityEmpty
		}
	}
	if availability != guardvars.AvailabilityObserved || observation.Snapshot.Samples <= 0 {
		return SessionHarness{}, false
	}
	return observation.Snapshot, true
}
