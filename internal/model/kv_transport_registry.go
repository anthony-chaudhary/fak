package model

import (
	"errors"
	"fmt"
	"net"
	"sort"
	"sync"

	"github.com/anthony-chaudhary/fak/internal/cachemeta"
)

type KVTransferBackend string

const (
	KVTransferBackendSHM     KVTransferBackend = "shm"
	KVTransferBackendTCP     KVTransferBackend = "tcp"
	KVTransferBackendUCXRDMA KVTransferBackend = "ucx-rdma"
	KVTransferBackendNVMeOF  KVTransferBackend = "nvme-of"
	KVTransferBackendObject  KVTransferBackend = "object"
)

var ErrKVTransferBackendUnavailable = errors.New("model: KV transfer backend unavailable")

// KVTransferBackendUnavailableError names the backend that failed closed.
type KVTransferBackendUnavailableError struct {
	Backend KVTransferBackend
	Reason  string
}

func (e KVTransferBackendUnavailableError) Error() string {
	if e.Reason == "" {
		return fmt.Sprintf("%s: %s", ErrKVTransferBackendUnavailable, e.Backend)
	}
	return fmt.Sprintf("%s: %s (%s)", ErrKVTransferBackendUnavailable, e.Backend, e.Reason)
}

func (e KVTransferBackendUnavailableError) Is(target error) bool {
	return target == ErrKVTransferBackendUnavailable
}

type KVTransferBackendSpec struct {
	Backend   KVTransferBackend
	Label     string
	FromTier  cachemeta.ResidencyTier
	ToTier    cachemeta.ResidencyTier
	Share     cachemeta.ShareKind
	Async     bool
	Witness   string
	Available bool
}

type KVTransportOpenRequest struct {
	Backend KVTransferBackend
	Pool    *PagedKVPool
	Conn    net.Conn
}

// KVTransportHandle is an opened backend plus any transport-owned cleanup.
type KVTransportHandle struct {
	Transport KVTransport
	Close     func() error
}

// KVTransportFactory opens one backend instance for a transfer receiver.
type KVTransportFactory func(KVTransportOpenRequest) (KVTransportHandle, error)

type kvTransportRegistration struct {
	spec    KVTransferBackendSpec
	factory KVTransportFactory
}

var (
	kvTransportMu    sync.RWMutex
	kvTransportOrder []KVTransferBackend
	kvTransports     = map[KVTransferBackend]kvTransportRegistration{}
)

func init() {
	registerKVTransportBackend(KVTransferBackendSpec{
		Backend:  KVTransferBackendSHM,
		Label:    "same-host shared-memory/in-process serializer",
		FromTier: cachemeta.TierDRAM,
		ToTier:   cachemeta.TierDRAM,
		Share:    cachemeta.ShareMmap,
		Witness:  "MarshalPagedKVTransfer -> UnmarshalPagedKVTransfer receipt",
	}, openSHMKVTransport)
	registerKVTransportBackend(KVTransferBackendSpec{
		Backend:  KVTransferBackendTCP,
		Label:    "TCP framed paged-KV transfer",
		FromTier: cachemeta.TierDRAM,
		ToTier:   cachemeta.TierRemote,
		Share:    cachemeta.ShareCopy,
		Witness:  "TCPKVTransport loopback byte-identical to shm receipt",
	}, openTCPKVTransport)
	registerKVTransportBackend(KVTransferBackendSpec{
		Backend:  KVTransferBackendUCXRDMA,
		Label:    "UCX/RDMA remote-memory transfer",
		FromTier: cachemeta.TierHBM,
		ToTier:   cachemeta.TierRemote,
		Share:    cachemeta.ShareRDMA,
		Async:    true,
		Witness:  "registered backend must emit the same checksum/lease receipt",
	}, nil)
	registerKVTransportBackend(KVTransferBackendSpec{
		Backend:  KVTransferBackendNVMeOF,
		Label:    "NVMe-oF/storage-tier transfer",
		FromTier: cachemeta.TierDRAM,
		ToTier:   cachemeta.TierDisk,
		Share:    cachemeta.ShareCopy,
		Async:    true,
		Witness:  "registered backend must emit the same checksum/lease receipt",
	}, nil)
	registerKVTransportBackend(KVTransferBackendSpec{
		Backend:  KVTransferBackendObject,
		Label:    "object-store cold-tier transfer",
		FromTier: cachemeta.TierDisk,
		ToTier:   cachemeta.TierRemote,
		Share:    cachemeta.ShareCopy,
		Async:    true,
		Witness:  "registered backend must emit the same checksum/lease receipt",
	}, nil)
}

func RegisterKVTransferBackend(spec KVTransferBackendSpec, factory KVTransportFactory) {
	kvTransportMu.Lock()
	defer kvTransportMu.Unlock()
	registerKVTransportBackendLocked(spec, factory)
}

func registerKVTransportBackend(spec KVTransferBackendSpec, factory KVTransportFactory) {
	kvTransportMu.Lock()
	defer kvTransportMu.Unlock()
	registerKVTransportBackendLocked(spec, factory)
}

func registerKVTransportBackendLocked(spec KVTransferBackendSpec, factory KVTransportFactory) {
	if spec.Backend == "" {
		return
	}
	if _, exists := kvTransports[spec.Backend]; !exists {
		kvTransportOrder = append(kvTransportOrder, spec.Backend)
	}
	spec.Available = factory != nil
	kvTransports[spec.Backend] = kvTransportRegistration{spec: spec, factory: factory}
}

// KVTransferBackendMatrix returns a stable copy of the known backend matrix.
func KVTransferBackendMatrix() []KVTransferBackendSpec {
	kvTransportMu.RLock()
	defer kvTransportMu.RUnlock()
	out := make([]KVTransferBackendSpec, 0, len(kvTransports))
	seen := map[KVTransferBackend]bool{}
	for _, backend := range kvTransportOrder {
		reg, ok := kvTransports[backend]
		if !ok {
			continue
		}
		out = append(out, reg.spec)
		seen[backend] = true
	}
	if len(seen) != len(kvTransports) {
		var extra []string
		for backend := range kvTransports {
			if !seen[backend] {
				extra = append(extra, string(backend))
			}
		}
		sort.Strings(extra)
		for _, backend := range extra {
			out = append(out, kvTransports[KVTransferBackend(backend)].spec)
		}
	}
	return out
}

func OpenKVTransferBackend(req KVTransportOpenRequest) (KVTransportHandle, error) {
	if req.Backend == "" {
		req.Backend = KVTransferBackendSHM
	}
	kvTransportMu.RLock()
	reg, ok := kvTransports[req.Backend]
	kvTransportMu.RUnlock()
	if !ok {
		return KVTransportHandle{}, KVTransferBackendUnavailableError{Backend: req.Backend, Reason: "not registered"}
	}
	if reg.factory == nil {
		return KVTransportHandle{}, KVTransferBackendUnavailableError{Backend: req.Backend, Reason: "no factory in this build"}
	}
	h, err := reg.factory(req)
	if err != nil {
		return KVTransportHandle{}, err
	}
	if h.Transport == nil {
		return KVTransportHandle{}, KVTransferBackendUnavailableError{Backend: req.Backend, Reason: "factory returned nil transport"}
	}
	h.Transport = backendStampedKVTransport{backend: req.Backend, inner: h.Transport}
	return h, nil
}

type KVTransferPath struct {
	SameHost    bool
	CrossNode   bool
	ColdTier    bool
	FromTier    cachemeta.ResidencyTier
	ToTier      cachemeta.ResidencyTier
	TCPFallback bool
}

func SelectKVTransferBackend(path KVTransferPath) KVTransferBackend {
	if path.ColdTier || path.ToTier == cachemeta.TierDisk {
		return KVTransferBackendNVMeOF
	}
	if path.ToTier == cachemeta.TierProvider {
		return KVTransferBackendObject
	}
	if path.CrossNode || path.ToTier == cachemeta.TierRemote {
		if path.TCPFallback {
			return KVTransferBackendTCP
		}
		return KVTransferBackendUCXRDMA
	}
	if path.SameHost {
		return KVTransferBackendSHM
	}
	return KVTransferBackendSHM
}

type backendStampedKVTransport struct {
	backend KVTransferBackend
	inner   KVTransport
}

func (t backendStampedKVTransport) Send(seq *PagedKV, transfer cachemeta.KVTransfer, from, n int) (PagedKVTransferReceipt, error) {
	if transfer.Backend == "" {
		transfer.Backend = string(t.backend)
	}
	return t.inner.Send(seq, transfer, from, n)
}

func openSHMKVTransport(req KVTransportOpenRequest) (KVTransportHandle, error) {
	if req.Pool == nil {
		return KVTransportHandle{}, errors.New("model: shm KV transfer needs a destination pool")
	}
	return KVTransportHandle{Transport: LocalKVTransport{Pool: req.Pool}}, nil
}

func openTCPKVTransport(req KVTransportOpenRequest) (KVTransportHandle, error) {
	if req.Pool == nil {
		return KVTransportHandle{}, errors.New("model: TCP KV transfer needs a destination pool")
	}
	if req.Conn != nil {
		return KVTransportHandle{
			Transport: NewTCPKVTransport(req.Conn, req.Pool),
			Close:     req.Conn.Close,
		}, nil
	}
	client, server := net.Pipe()
	done := make(chan error, 1)
	go func() {
		defer server.Close()
		done <- EchoKVTransferFrames(server)
	}()
	return KVTransportHandle{
		Transport: NewTCPKVTransport(client, req.Pool),
		Close: func() error {
			err := errors.Join(client.Close(), server.Close())
			select {
			case <-done:
			default:
			}
			return err
		},
	}, nil
}
