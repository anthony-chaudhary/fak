package gateway

import (
	"crypto/rand"
	"encoding/hex"
	"os"
	"strings"
)

func newTraceIdentity() string {
	id := strings.ToLower(strings.TrimSpace(os.Getenv("POD_NAME")))
	if id == "" {
		if h, err := os.Hostname(); err == nil {
			id = strings.ToLower(h)
		}
	}
	id = sanitizeTraceIdentity(id)
	var b [4]byte
	if _, err := rand.Read(b[:]); err != nil {
		return id // degenerate entropy source: the name alone still separates replicas
	}
	nonce := hex.EncodeToString(b[:])
	if id == "" {
		return nonce
	}
	return id + "-" + nonce
}

func sanitizeTraceIdentity(s string) string {
	var b strings.Builder
	lastDash := false
	for _, r := range s {
		switch {
		case (r >= 'a' && r <= 'z') || (r >= '0' && r <= '9'):
			b.WriteRune(r)
			lastDash = false
		default:
			if !lastDash && b.Len() > 0 {
				b.WriteByte('-')
			}
			lastDash = true
		}
	}
	out := strings.TrimRight(b.String(), "-")
	if len(out) > 32 {
		out = out[:32]
	}
	return out
}
