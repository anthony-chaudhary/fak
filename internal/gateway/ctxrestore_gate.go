package gateway

import "strings"

type restoreGate int

const (
	gateTombstone restoreGate = iota // flip restoreEntry.tombstoned (context control)
	gateSeal                         // flip restoreEntry.sealed (trust quarantine)
)

func (s *Server) gateRestoreByDigest(digest string, gate restoreGate) int {
	if s == nil {
		return 0
	}
	digest = strings.TrimSpace(digest)
	if digest == "" {
		return 0
	}
	purgeRestoreCAS(digest)
	s.ctxRestoreMu.Lock()
	defer s.ctxRestoreMu.Unlock()
	flipped := 0
	// Ranging a nil map is zero iterations, so a server that never stashed anything is a clean no-op.
	for _, sess := range s.ctxRestore {
		if sess == nil {
			continue
		}
		for i := range sess.entries {
			if sess.entries[i].id != digest {
				continue
			}
			switch gate {
			case gateTombstone:
				sess.entries[i].tombstoned = true
			case gateSeal:
				sess.entries[i].sealed = true
			}
			flipped++
		}
	}
	return flipped
}

func (s *Server) tombstoneRestore(digest string) int {
	return s.gateRestoreByDigest(digest, gateTombstone)
}

func (s *Server) sealRestore(digest string) int {
	return s.gateRestoreByDigest(digest, gateSeal)
}
