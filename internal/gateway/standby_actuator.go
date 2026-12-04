package gateway

import (
	"bufio"
	"context"
	"errors"
	"fmt"
	"net"
	"strconv"
	"strings"
	"sync"
	"time"
)

type StandbySlot struct {
	ID          string
	Role        WorkerRole
	Engine      EngineKind
	Endpoint    string
	StandbySock string
	KeeperSock  string
}

type StandbyWakeReceipt struct {
	SlotID      string        `json:"slot_id"`
	Role        WorkerRole    `json:"role"`
	At          time.Time     `json:"at"`
	WakeLatency time.Duration `json:"wake_latency_ns"`
	ReportedMs  float64       `json:"reported_ms"`
	Endpoint    string        `json:"endpoint,omitempty"`
}

type standbySlotState struct {
	slot   StandbySlot
	active bool
}

type StandbyWakeActuator struct {
	DialContext func(ctx context.Context, network, addr string) (net.Conn, error)
	Now         func() time.Time

	mu          sync.Mutex
	dialTimeout time.Duration
	slots       []*standbySlotState
	byID        map[string]*standbySlotState
	receipts    []StandbyWakeReceipt
}

func NewStandbyWakeActuator(slots []StandbySlot, dialTimeout time.Duration) *StandbyWakeActuator {
	if dialTimeout <= 0 {
		dialTimeout = 5 * time.Second
	}
	a := &StandbyWakeActuator{
		dialTimeout: dialTimeout,
		byID:        make(map[string]*standbySlotState, len(slots)),
	}
	for _, s := range slots {
		_ = a.RegisterSlot(s)
	}
	return a
}

func (a *StandbyWakeActuator) RegisterSlot(slot StandbySlot) error {
	if a == nil {
		return errors.New("gateway: nil standby actuator")
	}
	if strings.TrimSpace(slot.ID) == "" {
		return errors.New("gateway: standby slot id is required")
	}
	if strings.TrimSpace(slot.StandbySock) == "" {
		return errors.New("gateway: standby socket is required")
	}
	if slot.Engine == "" {
		slot.Engine = EngineNative
	}
	a.mu.Lock()
	defer a.mu.Unlock()
	if a.byID == nil {
		a.byID = make(map[string]*standbySlotState)
	}
	if _, exists := a.byID[slot.ID]; exists {
		return fmt.Errorf("gateway: duplicate standby slot %s", slot.ID)
	}
	st := &standbySlotState{slot: slot}
	a.slots = append(a.slots, st)
	a.byID[slot.ID] = st
	return nil
}

func (a *StandbyWakeActuator) Available(role WorkerRole) int {
	if a == nil {
		return 0
	}
	a.mu.Lock()
	defer a.mu.Unlock()
	n := 0
	for _, st := range a.slots {
		if !st.active && st.slot.Role == role {
			n++
		}
	}
	return n
}

func (a *StandbyWakeActuator) ReleaseToStandby(id string) bool {
	if a == nil {
		return false
	}
	a.mu.Lock()
	defer a.mu.Unlock()
	st, ok := a.byID[id]
	if !ok || !st.active {
		return false
	}
	st.active = false
	return true
}

func (a *StandbyWakeActuator) Receipts() []StandbyWakeReceipt {
	if a == nil {
		return nil
	}
	a.mu.Lock()
	defer a.mu.Unlock()
	out := make([]StandbyWakeReceipt, len(a.receipts))
	copy(out, a.receipts)
	return out
}

func (a *StandbyWakeActuator) Start(ctx context.Context, role WorkerRole, count int) ([]WorkerSpec, error) {
	if count < 0 {
		return nil, fmt.Errorf("gateway: negative standby wake count %d", count)
	}
	if count == 0 {
		return nil, nil
	}
	if a == nil {
		return nil, errors.New("gateway: nil standby actuator")
	}

	a.mu.Lock()
	candidates := make([]*standbySlotState, 0, count)
	for _, st := range a.slots {
		if !st.active && st.slot.Role == role {
			candidates = append(candidates, st)
			if len(candidates) == count {
				break
			}
		}
	}
	if len(candidates) < count {
		a.mu.Unlock()
		return nil, fmt.Errorf("gateway: only %d standby slots available for %s, want %d", len(candidates), role, count)
	}
	for _, st := range candidates {
		st.active = true
	}
	dialFn := a.DialContext
	if dialFn == nil {
		d := &net.Dialer{Timeout: a.dialTimeout}
		dialFn = d.DialContext
	}
	nowFn := a.Now
	if nowFn == nil {
		nowFn = time.Now
	}
	dialTimeout := a.dialTimeout
	a.mu.Unlock()

	specs := make([]WorkerSpec, 0, count)
	for i, st := range candidates {
		receipt, err := wakeStandbySlot(ctx, dialFn, nowFn, dialTimeout, st.slot)
		if err != nil {
			a.mu.Lock()
			for j := i; j < len(candidates); j++ {
				candidates[j].active = false
			}
			a.mu.Unlock()
			return nil, err
		}
		a.mu.Lock()
		a.receipts = append(a.receipts, receipt)
		a.mu.Unlock()

		engine := st.slot.Engine
		if engine == "" {
			engine = EngineNative
		}
		specs = append(specs, WorkerSpec{
			ID:       st.slot.ID,
			Role:     st.slot.Role,
			Engine:   engine,
			Endpoint: st.slot.Endpoint,
		})
	}
	return specs, nil
}

func wakeStandbySlot(
	ctx context.Context,
	dialFn func(ctx context.Context, network, addr string) (net.Conn, error),
	nowFn func() time.Time,
	dialTimeout time.Duration,
	slot StandbySlot,
) (StandbyWakeReceipt, error) {
	started := nowFn()
	conn, err := dialFn(ctx, "unix", slot.StandbySock)
	if err != nil {
		return StandbyWakeReceipt{}, fmt.Errorf("gateway: dial standby %s (%s): %w", slot.ID, slot.StandbySock, err)
	}
	defer conn.Close()

	if deadline, ok := ctx.Deadline(); ok {
		_ = conn.SetDeadline(deadline)
	} else {
		_ = conn.SetDeadline(time.Now().Add(dialTimeout))
	}

	cmd := "restore\n"
	if strings.TrimSpace(slot.KeeperSock) != "" {
		cmd = fmt.Sprintf("restore %s\n", strings.TrimSpace(slot.KeeperSock))
	}
	if _, err := conn.Write([]byte(cmd)); err != nil {
		return StandbyWakeReceipt{}, fmt.Errorf("gateway: write restore to %s: %w", slot.ID, err)
	}

	line, err := bufio.NewReader(conn).ReadString('\n')
	if err != nil && len(line) == 0 {
		return StandbyWakeReceipt{}, fmt.Errorf("gateway: read standby ack from %s: %w", slot.ID, err)
	}
	fields := strings.Fields(strings.TrimSpace(line))
	if len(fields) < 2 || fields[0] != "ready" {
		return StandbyWakeReceipt{}, fmt.Errorf("gateway: unexpected standby ack from %s: %q", slot.ID, strings.TrimSpace(line))
	}
	reportedMs, err := strconv.ParseFloat(fields[1], 64)
	if err != nil {
		return StandbyWakeReceipt{}, fmt.Errorf("gateway: parse standby ack latency from %s: %w", slot.ID, err)
	}

	finished := nowFn()
	return StandbyWakeReceipt{
		SlotID:      slot.ID,
		Role:        slot.Role,
		At:          finished,
		WakeLatency: finished.Sub(started),
		ReportedMs:  reportedMs,
		Endpoint:    slot.Endpoint,
	}, nil
}
