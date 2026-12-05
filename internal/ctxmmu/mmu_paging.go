package ctxmmu

import (
	"context"
	"fmt"
	"strings"
	"sync/atomic"

	"github.com/anthony-chaudhary/fak/internal/abi"
)

func (m *MMU) pageToPointer(ctx context.Context, orig abi.Ref, body []byte, hint string) (abi.Ref, bool) {
	handle := m.pageOut(ctx, body)
	if handle.Digest == "" {
		return abi.Ref{}, false
	}
	stub := map[string]any{
		"_paged":         true,
		"ref":            handle.Digest,
		"retrieval_tool": "fak_context_restore",
		"size":           len(body),
		"len":            len(body),
		"retrieval_call": map[string]any{"id": handle.Digest},
		"hint":           hint,
	}
	ref, ok := putJSON(ctx, stub)
	if !ok || ref.Len >= PointerMax {
		return abi.Ref{}, false
	}
	digest := handle.Digest
	m.mu.Lock()
	if m.held != nil {
		if _, exists := m.held[digest]; !exists {
			m.held[digest] = handle
			m.order = append(m.order, digest)
			abi.PinResolved(handle)
		}
		if m.cleared != nil {
			m.cleared[digest] = true
		}
		m.touchLocked(digest, holdNowMillis())
		m.evictExcessLocked()
	}
	m.mu.Unlock()

	m.stagePaged(digest, body)

	return ref, true
}

func (m *MMU) ResolvePagedRef(ctx context.Context, digest string) ([]byte, bool) {
	if m == nil {
		return nil, false
	}
	clean := strings.TrimPrefix(digest, "sha256:")
	if m.isQuarantined(digest) || m.isQuarantined(clean) {
		return nil, false
	}

	m.mu.Lock()
	key := clean
	handle, ok := m.held[clean]
	if !ok {
		key = digest
		handle, ok = m.held[digest]
	}
	if !ok {
		for k, h := range m.held {
			hClean := strings.TrimPrefix(h.Digest, "sha256:")
			if hClean == clean || h.Digest == digest || h.Digest == clean {
				key = k
				handle = h
				ok = true
				break
			}
		}
	}
	if ok {
		if !m.cleared[key] {
			m.mu.Unlock()
			return nil, false
		}
		if _, inHeld := m.held[clean]; inHeld && !m.cleared[clean] {
			m.mu.Unlock()
			return nil, false
		}
		m.touchLocked(key, holdNowMillis())
	}
	m.mu.Unlock()
	if !ok {
		if store := m.effectiveDiskStore(); store != nil && isHex64(clean) {
			if raw, err := recoverFromBlobfs(ctx, store, clean); err == nil && len(raw) > 0 {
				return raw, true
			} else if isCorruptionError(err) {
				return nil, false
			}
		}
		if staged, ok := m.getStaged(clean); ok && len(staged) > 0 {
			return staged, true
		}
		return nil, false
	}
	body, err := m.readPagedHandle(ctx, handle, clean)
	if err == nil && len(body) > 0 {
		return body, true
	}
	if isCorruptionError(err) {
		return nil, false
	}
	if staged, ok := m.getStaged(clean); ok && len(staged) > 0 {
		return staged, true
	}
	if handle.Digest != "" {
		if staged, ok := m.getStaged(handle.Digest); ok && len(staged) > 0 {
			return staged, true
		}
	}
	return nil, false
}

func ResolvePaged(ctx context.Context, digest string) ([]byte, bool) {
	clean := strings.TrimPrefix(digest, "sha256:")
	if IsQuarantined(clean) || IsQuarantined(digest) {
		return nil, false
	}
	activeMMUsMu.RLock()
	mmus := make([]*MMU, len(activeMMUs))
	copy(mmus, activeMMUs)
	activeMMUsMu.RUnlock()

	for _, m := range mmus {
		if m.isHeldUncleared(clean, digest) || m.isQuarantined(clean) || m.isQuarantined(digest) {
			return nil, false
		}
		if body, ok := m.ResolvePagedRef(ctx, digest); ok {
			return body, true
		}
	}
	for _, ra := range abi.ResultAdmitters() {
		if m, ok := ra.(*MMU); ok {
			if m.isHeldUncleared(clean, digest) || m.isQuarantined(clean) || m.isQuarantined(digest) {
				return nil, false
			}
			if body, ok := m.ResolvePagedRef(ctx, digest); ok {
				return body, true
			}
		}
	}
	if staged, ok := GetStagedPagedRef(clean); ok && len(staged) > 0 {
		return staged, true
	}
	return nil, false
}

func (m *MMU) digestToPointer(ctx context.Context, body []byte, digest, by string) (ptr abi.Ref, id string, ok bool) {
	handle := m.pageOut(ctx, body)
	if handle.Digest == "" {
		return abi.Ref{}, "", false
	}
	stub := map[string]any{"_paged": true, "ref": handle.Digest, "len": len(body), "digest": digest}
	if by != "" {
		stub["digest_by"] = by
	}
	ref, putOK := putJSON(ctx, stub)
	if !putOK || ref.Len >= PointerMax {
		return abi.Ref{}, "", false
	}
	id = fmt.Sprintf("d%d", atomic.AddInt64(&m.digested, 1))
	m.mu.Lock()
	m.held[id] = handle
	m.order = append(m.order, id)
	abi.PinResolved(handle)
	m.touchLocked(id, holdNowMillis())
	m.evictExcessLocked()
	m.mu.Unlock()

	m.stagePaged(handle.Digest, body)
	m.stagePaged(id, body)

	return ref, id, true
}

func (m *MMU) pageOut(ctx context.Context, body []byte) abi.Ref {
	return m.pageOutWithBackend(ctx, m.codecID(), body)
}

func (m *MMU) pageOutWithBackend(ctx context.Context, codec string, body []byte) abi.Ref {
	if codec == "" {
		codec = m.codecID()
	}
	if store := m.explicitDiskStore(); store != nil && (codec == "blob" || codec == "blobfs") {
		if digest, err := spillToBlobfs(ctx, store, body, true); err == nil && digest != "" {
			return abi.Ref{
				Kind:   abi.RefBlob,
				Digest: digest,
				Len:    int64(len(body)),
			}
		}
	}
	if b, ok := abi.PageOut(codec); ok {
		inline := abi.Ref{Kind: abi.RefInline, Inline: body, Len: int64(len(body))}
		if h, err := b.PageOut(ctx, inline); err == nil {
			return h
		}
	}
	if store := m.effectiveDiskStore(); store != nil {
		if digest, err := spillToBlobfs(ctx, store, body, true); err == nil && digest != "" {
			return abi.Ref{
				Kind:   abi.RefBlob,
				Digest: digest,
				Len:    int64(len(body)),
			}
		}
	}
	return abi.Ref{}
}

func (m *MMU) readPagedHandle(ctx context.Context, handle abi.Ref, fallbackID string) ([]byte, error) {
	expected := cleanDigest(handle.Digest)
	if !isHex64(expected) {
		expected = cleanDigest(fallbackID)
	}
	codec := m.codecID()
	if store := m.explicitDiskStore(); store != nil && (codec == "blob" || codec == "blobfs") && isHex64(expected) {
		raw, err := recoverFromBlobfs(ctx, store, expected)
		if err == nil && len(raw) > 0 {
			return raw, nil
		}
		if isCorruptionError(err) {
			return nil, err
		}
	}
	if b, has := abi.PageOut(codec); has {
		ref, err := b.PageIn(ctx, handle)
		if isCorruptionError(err) {
			return nil, err
		}
		if err == nil && len(ref.Inline) > 0 {
			if isHex64(expected) {
				if verr := verifyPayloadSHA256(expected, ref.Inline); verr != nil {
					return nil, verr
				}
			}
			return ref.Inline, nil
		}
	}
	if store := m.effectiveDiskStore(); store != nil && isHex64(expected) {
		raw, err := recoverFromBlobfs(ctx, store, expected)
		if err == nil && len(raw) > 0 {
			return raw, nil
		}
		if isCorruptionError(err) {
			return nil, err
		}
	}
	if res := abi.ActiveResolver(); res != nil {
		raw, err := res.Resolve(ctx, handle)
		if isCorruptionError(err) {
			return nil, err
		}
		if err == nil && len(raw) > 0 {
			if isHex64(expected) {
				if verr := verifyPayloadSHA256(expected, raw); verr != nil {
					return nil, verr
				}
			}
			return raw, nil
		}
	}
	return nil, nil
}

func (m *MMU) Clear(id string) {
	m.mu.Lock()
	clean := strings.TrimPrefix(id, "sha256:")
	var clearedHandle abi.Ref
	var clearedKey string
	if h, ok := m.held[id]; ok {
		clearedKey = id
		clearedHandle = h
	} else if h, ok := m.held[clean]; ok {
		clearedKey = clean
		clearedHandle = h
	} else {
		for k, h := range m.held {
			hClean := strings.TrimPrefix(h.Digest, "sha256:")
			if k == clean || hClean == clean || h.Digest == id || h.Digest == clean {
				clearedKey = k
				clearedHandle = h
				break
			}
		}
	}
	m.mu.Unlock()

	if clearedKey == "" || m.clearQuarantineAuthority(clearedKey, id, clean, clearedHandle.Digest) != nil {
		return
	}

	m.mu.Lock()
	if current, ok := m.held[clearedKey]; ok && current.Digest == clearedHandle.Digest {
		m.cleared[clearedKey] = true
		m.touchLocked(clearedKey, holdNowMillis())
	}
	m.mu.Unlock()
}

func (m *MMU) evictExcessLocked() {
	for len(m.held) > m.maxHeld && m.orderHead < len(m.order) {
		old := m.order[m.orderHead]
		m.orderHead++
		if h, ok := m.held[old]; ok {
			abi.UnpinResolved(h)
			delete(m.held, old)
			delete(m.cleared, old)
			delete(m.lastTouch, old)
			m.unstagePaged(old)
			if h.Digest != "" {
				m.unstagePaged(h.Digest)
			}
			atomic.AddInt64(&m.evicted, 1)
		}
	}
	if m.orderHead > 0 && m.orderHead*2 >= len(m.order) {
		n := copy(m.order, m.order[m.orderHead:])
		m.order = m.order[:n]
		m.orderHead = 0
	}
}

func (m *MMU) PageIn(ctx context.Context, id string) ([]byte, error) {
	m.mu.Lock()
	handle, ok := m.held[id]
	cleared := m.cleared[id]
	if ok {
		m.touchLocked(id, holdNowMillis())
	}
	m.mu.Unlock()
	if !ok {
		return nil, fmt.Errorf("ctxmmu: no quarantined result %s", id)
	}
	if !cleared {
		return nil, fmt.Errorf("ctxmmu: page-in of %s refused — no witness clear()", id)
	}
	body, err := m.readPagedHandle(ctx, handle, id)
	if err == nil && len(body) > 0 {
		return body, nil
	}
	if isCorruptionError(err) {
		return nil, err
	}
	if staged, ok := m.getStaged(handle.Digest); ok && len(staged) > 0 {
		return staged, nil
	}
	if staged, ok := m.getStaged(id); ok && len(staged) > 0 {
		return staged, nil
	}
	return nil, fmt.Errorf("ctxmmu: no page-out backend")
}

func (m *MMU) Override(ctx context.Context, id, justification string) ([]byte, error) {
	justification = strings.TrimSpace(justification)
	if len(justification) < 3 {
		return nil, fmt.Errorf("ctxmmu: override of %s requires a non-empty justification (>=3 chars)", id)
	}
	m.mu.Lock()
	handle, ok := m.held[id]
	m.mu.Unlock()
	if !ok {
		return nil, fmt.Errorf("ctxmmu: no quarantined result %s", id)
	}

	clean := strings.TrimPrefix(id, "sha256:")
	if err := m.clearQuarantineAuthority(id, clean, handle.Digest); err != nil {
		return nil, fmt.Errorf("ctxmmu: persist quarantine override: %w", err)
	}
	m.mu.Lock()
	current, stillHeld := m.held[id]
	if stillHeld && current.Digest == handle.Digest {
		m.cleared[id] = true
		m.touchLocked(id, holdNowMillis())
	}
	m.mu.Unlock()
	if !stillHeld || current.Digest != handle.Digest {
		return nil, fmt.Errorf("ctxmmu: quarantined result %s changed during override", id)
	}

	m.logSecurityOverride(nil, abi.ReasonNone, justification, "quarantine_override:"+id)

	body, err := m.readPagedHandle(ctx, handle, id)
	if err == nil && len(body) > 0 {
		return body, nil
	}
	if isCorruptionError(err) {
		return nil, err
	}
	if staged, ok := m.getStaged(handle.Digest); ok && len(staged) > 0 {
		return staged, nil
	}
	if staged, ok := m.getStaged(id); ok && len(staged) > 0 {
		return staged, nil
	}
	return nil, fmt.Errorf("ctxmmu: no page-out backend")
}

func (m *MMU) ClearWithOverride(id, justification string) error {
	justification = strings.TrimSpace(justification)
	if len(justification) < 3 {
		return fmt.Errorf("ctxmmu: clearance of %s requires a non-empty justification (>=3 chars)", id)
	}
	m.mu.Lock()
	handle, ok := m.held[id]
	if !ok {
		m.mu.Unlock()
		return fmt.Errorf("ctxmmu: no quarantined result %s", id)
	}
	m.mu.Unlock()
	if err := m.clearQuarantineAuthority(id, handle.Digest); err != nil {
		return fmt.Errorf("ctxmmu: persist quarantine clearance: %w", err)
	}
	m.mu.Lock()
	current, stillHeld := m.held[id]
	if stillHeld && current.Digest == handle.Digest {
		m.cleared[id] = true
		m.touchLocked(id, holdNowMillis())
	}
	m.mu.Unlock()
	if !stillHeld || current.Digest != handle.Digest {
		return fmt.Errorf("ctxmmu: quarantined result %s changed during clearance", id)
	}

	m.logSecurityOverride(nil, abi.ReasonNone, justification, "quarantine_clear:"+id)
	return nil
}

func (m *MMU) Held() map[string]abi.Ref {
	m.mu.Lock()
	defer m.mu.Unlock()
	out := make(map[string]abi.Ref, len(m.held))
	for id, h := range m.held {
		out[id] = h
	}
	return out
}

func (m *MMU) Cleared() map[string]bool {
	m.mu.Lock()
	defer m.mu.Unlock()
	out := make(map[string]bool, len(m.cleared))
	for id, ok := range m.cleared {
		out[id] = ok
	}
	return out
}

func (m *MMU) HeldLen() int {
	m.mu.Lock()
	defer m.mu.Unlock()
	return len(m.held)
}

func (m *MMU) Evicted() int64 { return atomic.LoadInt64(&m.evicted) }

func (m *MMU) Screened() int64 { return atomic.LoadInt64(&m.screened) }

func (m *MMU) Digested() int64 { return atomic.LoadInt64(&m.digested) }

func (m *MMU) PollutionRate() (quarantined, total int64, rate float64) {
	q := atomic.LoadInt64(&m.quarantine)
	t := atomic.LoadInt64(&m.total)
	if t > 0 {
		rate = float64(q) / float64(t)
	}
	return q, t, rate
}

func Quarantined(r *abi.Result) bool {
	return r != nil && r.Meta != nil && r.Meta["quarantine_id"] != ""
}
