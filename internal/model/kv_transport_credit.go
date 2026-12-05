package model

import "sync"

type CreditKey struct {
	Receiver string
	Sender   string
	QoS      string
}

type creditTally struct {
	Granted    int64
	Reserved   int64
	Consumed   int64
	GrantEpoch uint64
	GrantSeq   uint64
	hasGrant   bool
}

type CreditLedger struct {
	mu      sync.Mutex
	tallies map[CreditKey]*creditTally
}

func NewCreditLedger() *CreditLedger {
	return &CreditLedger{tallies: map[CreditKey]*creditTally{}}
}

func (l *CreditLedger) tallyLocked(key CreditKey) *creditTally {
	t := l.tallies[key]
	if t == nil {
		t = &creditTally{}
		l.tallies[key] = t
	}
	return t
}

func (l *CreditLedger) Grant(key CreditKey, epoch, seq uint64, cumulative int64) bool {
	l.mu.Lock()
	defer l.mu.Unlock()
	t := l.tallyLocked(key)
	if t.hasGrant && !newerGrant(epoch, seq, t.GrantEpoch, t.GrantSeq) {
		return false
	}
	t.hasGrant = true
	t.GrantEpoch = epoch
	t.GrantSeq = seq
	if cumulative <= t.Granted {
		return false
	}
	t.Granted = cumulative
	return true
}

func newerGrant(epoch, seq, lastEpoch, lastSeq uint64) bool {
	if epoch != lastEpoch {
		return epoch > lastEpoch
	}
	return seq > lastSeq
}

func (l *CreditLedger) Available(key CreditKey) int64 {
	l.mu.Lock()
	defer l.mu.Unlock()
	t := l.tallies[key]
	if t == nil {
		return 0
	}
	return availableLocked(t)
}

func availableLocked(t *creditTally) int64 {
	avail := t.Granted - t.Reserved - t.Consumed
	if avail < 0 {
		return 0
	}
	return avail
}

func (l *CreditLedger) TryReserve(key CreditKey, n int64) bool {
	if n <= 0 {
		return true
	}
	l.mu.Lock()
	defer l.mu.Unlock()
	t := l.tallyLocked(key)
	if availableLocked(t) < n {
		return false
	}
	t.Reserved += n
	return true
}

func (l *CreditLedger) Rollback(key CreditKey, n int64) {
	if n <= 0 {
		return
	}
	l.mu.Lock()
	defer l.mu.Unlock()
	t := l.tallyLocked(key)
	if n > t.Reserved {
		n = t.Reserved
	}
	t.Reserved -= n
}

func (l *CreditLedger) Consume(key CreditKey, n int64) int64 {
	if n <= 0 {
		return 0
	}
	l.mu.Lock()
	defer l.mu.Unlock()
	t := l.tallyLocked(key)
	if n > t.Reserved {
		n = t.Reserved
	}
	t.Reserved -= n
	t.Consumed += n
	return n
}

type CreditSnapshot struct {
	Granted    int64
	Reserved   int64
	Consumed   int64
	Available  int64
	GrantEpoch uint64
	GrantSeq   uint64
}

// Snapshot returns the counters for one tuple.
func (l *CreditLedger) Snapshot(key CreditKey) CreditSnapshot {
	l.mu.Lock()
	defer l.mu.Unlock()
	t := l.tallies[key]
	if t == nil {
		return CreditSnapshot{}
	}
	return CreditSnapshot{
		Granted:    t.Granted,
		Reserved:   t.Reserved,
		Consumed:   t.Consumed,
		Available:  availableLocked(t),
		GrantEpoch: t.GrantEpoch,
		GrantSeq:   t.GrantSeq,
	}
}
