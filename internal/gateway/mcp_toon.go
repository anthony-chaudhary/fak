package gateway

import (
	"bytes"
	"encoding/json"
	"os"
	"strings"

	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/internal/toon"
)

func toonWireEnabled() bool {
	switch strings.ToLower(strings.TrimSpace(os.Getenv("FAK_TOON_WIRE"))) {
	case "1", "on", "true", "yes":
		return true
	}
	return false
}

func toonCacheResident(v any) bool {
	switch r := v.(type) {
	case SyscallResponse:
		return r.Verdict.By == "vdso"
	case *SyscallResponse:
		return r != nil && r.Verdict.By == "vdso"
	}
	return false
}

func toonHeadRaw(jsonBytes []byte) json.RawMessage {
	d := json.NewDecoder(bytes.NewReader(jsonBytes))
	t, err := d.Token()
	if err != nil {
		return nil
	}
	switch t {
	case json.Delim('{'):
		if _, err := d.Token(); err != nil { // first key (or '}' on an empty object)
			return nil
		}
	case json.Delim('['):
	default:
		return jsonBytes // scalar: the whole value is the head
	}
	var raw json.RawMessage
	if err := d.Decode(&raw); err != nil {
		return nil
	}
	return raw
}

func toonWireText(jsonBytes []byte, cacheResident bool) (string, bool) {
	if !toonWireEnabled() {
		return "", false
	}
	var payload any
	if err := json.Unmarshal(jsonBytes, &payload); err != nil {
		return "", false
	}
	d := toon.Decide(payload, toon.DecideInput{
		CacheResident: cacheResident,
		Volatile:      agent.HeadValueIsVolatile(toonHeadRaw(jsonBytes)),
	})
	if !d.Encode {
		return "", false
	}
	enc, err := toon.Encode(payload, toon.Options{})
	if err != nil {
		return "", false
	}
	return string(enc), true
}
