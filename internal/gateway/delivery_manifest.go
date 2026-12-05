package gateway

import (
	"encoding/json"
	"fmt"
	"os"
	"sync"

	"github.com/anthony-chaudhary/fak/internal/egressfloor"
)

type deliveryManifest struct {
	Egress struct {
		DeliveryAllow map[string][]string `json:"delivery_allow"`
	} `json:"egress"`
}

func DeliveryPolicyFromManifest(raw []byte) (egressfloor.DeliveryPolicy, error) {
	var m deliveryManifest
	if len(raw) > 0 {
		if err := json.Unmarshal(raw, &m); err != nil {
			return egressfloor.DeliveryPolicy{}, fmt.Errorf("delivery allowlist: parse manifest: %w", err)
		}
	}
	if len(m.Egress.DeliveryAllow) == 0 {
		return egressfloor.DeliveryPolicy{}, nil
	}
	allow := make(map[egressfloor.Platform][]string, len(m.Egress.DeliveryAllow))
	for platform, dests := range m.Egress.DeliveryAllow {
		allow[egressfloor.Platform(platform)] = append([]string(nil), dests...)
	}
	return egressfloor.DeliveryPolicy{Allow: allow}, nil
}

type DeliveryLedger struct {
	mu   sync.Mutex
	path string
	err  error
}

func OpenDeliveryLedger(path string) *DeliveryLedger { return &DeliveryLedger{path: path} }

func (l *DeliveryLedger) Witness(line string) {
	l.mu.Lock()
	defer l.mu.Unlock()
	f, err := os.OpenFile(l.path, os.O_APPEND|os.O_CREATE|os.O_WRONLY, 0o644)
	if err != nil {
		l.err = err
		return
	}
	defer f.Close()
	if _, err := f.WriteString(line + "\n"); err != nil {
		l.err = err
	}
}

func (l *DeliveryLedger) Err() error {
	l.mu.Lock()
	defer l.mu.Unlock()
	return l.err
}

// Path is the ledger file path (for tests and operator diagnostics).
func (l *DeliveryLedger) Path() string { return l.path }

func NewManifestDeliverySender(manifest []byte, ledger *DeliveryLedger, transport DeliveryTransport) (DeliverySender, error) {
	policy, err := DeliveryPolicyFromManifest(manifest)
	if err != nil {
		return DeliverySender{}, err
	}
	s := DeliverySender{Policy: policy, Transport: transport}
	if ledger != nil {
		s.Witness = ledger.Witness
	}
	return s, nil
}
