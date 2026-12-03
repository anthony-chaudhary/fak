package model

import (
	"errors"
	"fmt"
	"strconv"
	"strings"
	"sync"
	"time"
)

// EnvHalogenRetryGraceS configures how long a paused reply is held on a
// transient client disconnect before the reply state is discarded.
const EnvHalogenRetryGraceS = "HALOGEN_RETRY_GRACE_S"

// DefaultRetryGrace is used when HALOGEN_RETRY_GRACE_S is unset.
const DefaultRetryGrace = 30 * time.Second

// ParseRetryGraceFromEnv parses HALOGEN_RETRY_GRACE_S in seconds.
// An empty value returns fallback. Zero disables grace holding.
func ParseRetryGraceFromEnv(getenv func(string) string, fallback time.Duration) (time.Duration, error) {
	if getenv == nil {
		return fallback, nil
	}
	raw := strings.TrimSpace(getenv(EnvHalogenRetryGraceS))
	if raw == "" {
		return fallback, nil
	}
	secs, err := strconv.ParseFloat(raw, 64)
	if err != nil {
		return 0, fmt.Errorf("invalid %s=%q: %w", EnvHalogenRetryGraceS, raw, err)
	}
	if secs < 0 {
		return 0, fmt.Errorf("invalid %s=%q: must be >= 0", EnvHalogenRetryGraceS, raw)
	}
	return time.Duration(secs * float64(time.Second)), nil
}

// HeldReply captures a paused generation reply awaiting client reconnection.
type HeldReply struct {
	SessionID   string
	ReplyID     string
	Content     string
	Cursor      int
	PausedAt    time.Time
	ExpiresAt   time.Time
	Disconnects int
}

// RetryGraceHoldManager holds paused replies across transient disconnects for
// up to the configured grace duration.
type RetryGraceHoldManager struct {
	mu    sync.Mutex
	grace time.Duration
	nowFn func() time.Time
	held  map[string]*HeldReply
}

// NewRetryGraceHoldManager creates a manager with the given grace duration.
// If nowFn is nil, time.Now is used.
func NewRetryGraceHoldManager(grace time.Duration, nowFn func() time.Time) *RetryGraceHoldManager {
	if nowFn == nil {
		nowFn = time.Now
	}
	return &RetryGraceHoldManager{
		grace: grace,
		nowFn: nowFn,
		held:  make(map[string]*HeldReply),
	}
}

func holdKey(sessionID, replyID string) string {
	return sessionID + "\x00" + replyID
}

// Hold stores or updates a paused reply for the configured grace window.
func (m *RetryGraceHoldManager) Hold(sessionID, replyID, content string, cursor int) (*HeldReply, error) {
	if strings.TrimSpace(sessionID) == "" || strings.TrimSpace(replyID) == "" {
		return nil, errors.New("sessionID and replyID must be non-empty")
	}
	if cursor < 0 {
		return nil, errors.New("cursor must be >= 0")
	}
	if m.grace <= 0 {
		return nil, errors.New("retry grace hold is disabled")
	}

	m.mu.Lock()
	defer m.mu.Unlock()

	now := m.nowFn()
	key := holdKey(sessionID, replyID)
	disconnects := 1
	if existing, ok := m.held[key]; ok && !now.After(existing.ExpiresAt) {
		disconnects = existing.Disconnects + 1
	}
	entry := &HeldReply{
		SessionID:   sessionID,
		ReplyID:     replyID,
		Content:     content,
		Cursor:      cursor,
		PausedAt:    now,
		ExpiresAt:   now.Add(m.grace),
		Disconnects: disconnects,
	}
	m.held[key] = entry
	cp := *entry
	return &cp, nil
}

// Resume retrieves and removes a held reply if it has not expired.
func (m *RetryGraceHoldManager) Resume(sessionID, replyID string) (*HeldReply, bool) {
	m.mu.Lock()
	defer m.mu.Unlock()

	key := holdKey(sessionID, replyID)
	entry, ok := m.held[key]
	if !ok {
		return nil, false
	}
	delete(m.held, key)
	if m.nowFn().After(entry.ExpiresAt) {
		return nil, false
	}
	cp := *entry
	return &cp, true
}

// PruneExpired removes all expired held replies and returns the count removed.
func (m *RetryGraceHoldManager) PruneExpired() int {
	m.mu.Lock()
	defer m.mu.Unlock()

	now := m.nowFn()
	removed := 0
	for k, v := range m.held {
		if now.After(v.ExpiresAt) {
			delete(m.held, k)
			removed++
		}
	}
	return removed
}

// ActiveCount returns the number of non-expired held replies.
func (m *RetryGraceHoldManager) ActiveCount() int {
	m.mu.Lock()
	defer m.mu.Unlock()

	now := m.nowFn()
	count := 0
	for _, v := range m.held {
		if !now.After(v.ExpiresAt) {
			count++
		}
	}
	return count
}
