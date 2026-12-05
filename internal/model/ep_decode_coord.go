package model

import (
	"encoding/binary"
	"errors"
	"fmt"
	"sync"
	"time"
)

type epDecodeOp byte

const (
	epOpPrefill  epDecodeOp = 1
	epOpStep     epDecodeOp = 2
	epOpShutdown epDecodeOp = 3
)

func encodeEPDecodeFrame(op epDecodeOp, pos int, ids []int) []byte {
	buf := make([]byte, 9+4*len(ids))
	buf[0] = byte(op)
	binary.LittleEndian.PutUint32(buf[1:5], uint32(int32(pos)))
	binary.LittleEndian.PutUint32(buf[5:9], uint32(len(ids)))
	for i, id := range ids {
		binary.LittleEndian.PutUint32(buf[9+4*i:13+4*i], uint32(int32(id)))
	}
	return buf
}

func decodeEPDecodeFrame(payload []byte) (epDecodeOp, int, []int, error) {
	if len(payload) < 9 {
		return 0, 0, nil, fmt.Errorf("model: EP decode frame too short: %d bytes, want >=9", len(payload))
	}
	op := epDecodeOp(payload[0])
	pos := int(int32(binary.LittleEndian.Uint32(payload[1:5])))
	count := int(binary.LittleEndian.Uint32(payload[5:9]))
	if pos < 0 {
		return 0, 0, nil, fmt.Errorf("model: EP decode frame pos=%d, want >=0", pos)
	}
	if count < 0 || 9+4*count != len(payload) {
		return 0, 0, nil, fmt.Errorf("model: EP decode frame len=%d, want %d for count=%d", len(payload), 9+4*count, count)
	}
	switch op {
	case epOpPrefill:
	case epOpStep:
		if count != 1 {
			return 0, 0, nil, fmt.Errorf("model: EP STEP frame count=%d, want 1", count)
		}
	case epOpShutdown:
		if count != 0 {
			return 0, 0, nil, fmt.Errorf("model: EP SHUTDOWN frame count=%d, want 0", count)
		}
	default:
		return 0, 0, nil, fmt.Errorf("model: EP decode frame unknown op %d", op)
	}
	ids := make([]int, count)
	for i := range ids {
		ids[i] = int(int32(binary.LittleEndian.Uint32(payload[9+4*i : 13+4*i])))
	}
	return op, pos, ids, nil
}

type EPDecodeCoordinator struct {
	g          *DistComm
	v41Timeout time.Duration
	v41Owner   *Session
	mu         sync.Mutex
}

func NewEPDecodeCoordinator(g *DistComm) (*EPDecodeCoordinator, error) {
	if g == nil {
		return nil, fmt.Errorf("model: NewEPDecodeCoordinator needs a process group, got nil")
	}
	if g.Rank() != 0 {
		return nil, fmt.Errorf("model: NewEPDecodeCoordinator must run on rank 0, got rank %d", g.Rank())
	}
	return &EPDecodeCoordinator{g: g}, nil
}

func (c *EPDecodeCoordinator) announce(owner *Session, op epDecodeOp, pos int, ids []int) func() {
	c.mu.Lock()
	if c.v41Timeout > 0 {
		if owner == nil || (c.v41Owner != nil && c.v41Owner != owner) {
			c.mu.Unlock()
			panic(fmt.Errorf("%w: another root Session still owns the group; close it before starting a request", ErrV41ExpertParallel))
		}
		if c.v41Owner == nil && (op != epOpPrefill || pos != 0) {
			c.mu.Unlock()
			panic(fmt.Errorf("%w: a new root Session must start with an uncached Prefill", ErrV41ExpertParallel))
		}
		c.v41Owner = owner
	}
	if _, err := c.broadcast(encodeEPDecodeFrame(op, pos, ids)); err != nil {
		c.mu.Unlock()
		panic(fmt.Sprintf("model: EP decode coordinator broadcast (op=%d pos=%d n=%d) failed, the process group is desynced and every following collective would hang: %v", op, pos, len(ids), err))
	}
	return c.mu.Unlock
}

func (c *EPDecodeCoordinator) Shutdown() error {
	c.mu.Lock()
	defer c.mu.Unlock()
	if _, err := c.broadcast(encodeEPDecodeFrame(epOpShutdown, 0, nil)); err != nil {
		return fmt.Errorf("model: EP decode coordinator shutdown broadcast: %w", err)
	}
	return nil
}

func (m *Model) SetEPDecodeCoordinator(c *EPDecodeCoordinator) {
	if c != nil && m.Cfg.IsDeepSeekV41() {
		c.v41Timeout = v41EPRoundTimeout
	}
	m.epCoord = c
}

func (m *Model) EPDecodeCoordinated() bool { return m != nil && m.epCoord != nil }

func (s *Session) epSeqLen() int {
	if s.M != nil && s.M.Cfg.IsDeepSeekV41() {
		if s.v41Forward == nil {
			return 0
		}
		return len(s.v41Forward.history)
	}
	if s.halKV != nil {
		return s.halKV.Len()
	}
	if s.Cache == nil {
		return 0
	}
	return s.Cache.Len()
}

func (s *Session) epAnnounce(op epDecodeOp, ids []int) func() {
	if s == nil || s.M == nil {
		return nil
	}
	if s.M.v41EPRequested() {
		c, _, err := s.M.v41EPPlan()
		if err != nil {
			panic(err)
		}
		if c.g.Rank() == 0 && s.M.epCoord == nil {
			panic(fmt.Errorf("%w: rank-0 Session requires a decode coordinator", ErrV41ExpertParallel))
		}
	}
	if s.M.epCoord == nil {
		return nil
	}
	if s.M.Cfg.IsDeepSeekV41() {
		c, _, err := s.M.v41EPPlan()
		if err != nil || c == nil || c.g != s.M.epCoord.g {
			panic(fmt.Errorf("%w: coordinator does not match exact transport: %v", ErrV41ExpertParallel, err))
		}
	}
	return s.M.epCoord.announce(s, op, s.epSeqLen(), ids)
}

type EPFollowerPanicError struct {
	value     any
	operation string
}

func (e *EPFollowerPanicError) Error() string {
	return fmt.Sprintf("model: EP follower %s panic: %v", e.operation, e.value)
}

func (e *EPFollowerPanicError) PanicValue() any { return e.value }

func (e *EPFollowerPanicError) Unwrap() error {
	err, _ := e.value.(error)
	return err
}

func RunEPFollower(g *DistComm, newSession func() *Session) error {
	return RunEPFollowerWithResult(g, newSession).Err
}

type EPFollowerRetirement struct {
	AcceptedSessions uint64
	CloseAttempts    uint64
	CloseCompletions uint64
	Available        bool
}

type EPFollowerResult struct {
	Err        error
	Retirement EPFollowerRetirement
}

func RunEPFollowerWithResult(g *DistComm, newSession func() *Session) (out EPFollowerResult) {
	out.Retirement.Available = true
	out.Err = runEPFollowerWithRetirement(g, newSession, &out.Retirement)
	return out
}

func (r *EPFollowerRetirement) increment(counter *uint64) {
	if *counter == ^uint64(0) {
		r.Available = false
		return
	}
	*counter += 1
}

func runEPFollowerWithRetirement(g *DistComm, newSession func() *Session, retirement *EPFollowerRetirement) (err error) {
	if g == nil {
		return fmt.Errorf("model: RunEPFollower needs a process group, got nil")
	}
	if g.Rank() == 0 {
		return fmt.Errorf("model: RunEPFollower must run on a follower rank (>0), got rank 0")
	}
	if newSession == nil {
		return fmt.Errorf("model: RunEPFollower needs a session factory, got nil")
	}
	var sess *Session
	closeSession := func() {
		owned := sess
		sess = nil
		if owned != nil {
			retirement.increment(&retirement.CloseAttempts)
			owned.Close()
			retirement.increment(&retirement.CloseCompletions)
		}
	}
	defer func() {
		if r := recover(); r != nil {
			err = &EPFollowerPanicError{value: r, operation: "loop"}
		}
		failed := err != nil
		if failed {
			err = epFollowerAppendFailure(err, epFollowerCleanup("abort", g.abortV41EP))
		}
		if closeErr := epFollowerCleanup("Session.Close", closeSession); closeErr != nil {
			err = epFollowerAppendFailure(err, closeErr)
			if !failed {
				err = epFollowerAppendFailure(err, epFollowerCleanup("abort", g.abortV41EP))
			}
		}
	}()
	for {
		payload, err := g.BroadcastFromRoot(nil)
		if err != nil {
			return fmt.Errorf("model: EP follower rank %d recv frame: %w", g.Rank(), err)
		}
		op, pos, ids, err := decodeEPDecodeFrame(payload)
		if err != nil {
			return err
		}
		switch op {
		case epOpPrefill:
			// pos 0 opens a new request: rank 0 started a fresh session, so the mirror does too.
			if pos == 0 {
				closeSession()
				sess = newSession()
				if sess != nil {
					retirement.increment(&retirement.AcceptedSessions)
				}
			}
			if err := epCheckMirror(g, sess, op, pos); err != nil {
				return err
			}
			_ = sess.Prefill(ids)
		case epOpStep:
			if err := epCheckMirror(g, sess, op, pos); err != nil {
				return err
			}
			_ = sess.Step(ids[0])
		case epOpShutdown:
			return nil
		}
	}
}

func epFollowerCleanup(operation string, fn func()) (err error) {
	defer func() {
		if value := recover(); value != nil {
			err = &EPFollowerPanicError{value: value, operation: operation}
		}
	}()
	fn()
	return nil
}

func epFollowerAppendFailure(primary, cleanup error) error {
	if cleanup == nil {
		return primary // Preserve ordinary returned-error identity.
	}
	if primary == nil {
		return cleanup
	}
	return errors.Join(primary, cleanup)
}

func epCheckMirror(g *DistComm, sess *Session, op epDecodeOp, pos int) error {
	if sess == nil {
		return fmt.Errorf("model: EP follower rank %d got op=%d at pos %d before any PREFILL opened a mirror session", g.Rank(), op, pos)
	}
	if sess.M != nil && sess.M.Cfg.IsDeepSeekV41() {
		c, _, err := sess.M.v41EPPlan()
		if err != nil || c == nil || c.g != g || sess.M.epCoord != nil {
			return fmt.Errorf("%w: follower Session does not belong to the frame process group: %v", ErrV41ExpertParallel, err)
		}
	}
	if got := sess.epSeqLen(); got != pos {
		return fmt.Errorf("model: EP follower rank %d mirror desync — rank 0 runs op=%d at pos %d but this rank's mirror is at pos %d; the reduce would sum a partial computed from a different context (rank 0 must not resume a coordinated session from a restored prefix cache)", g.Rank(), op, pos, got)
	}
	return nil
}
