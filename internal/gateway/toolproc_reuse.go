package gateway

import (
	"context"
	"encoding/json"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/anthony-chaudhary/fak/internal/ctxmmu"
	"github.com/anthony-chaudhary/fak/internal/toolproc"
	"github.com/anthony-chaudhary/fak/internal/toolprocgate"
	"github.com/anthony-chaudhary/fak/internal/vdso"
)

const (
	ReuseIdentityMetaKey   = "reuse_identity"
	ReuseSavedBytesMetaKey = "reuse_saved_bytes"
	ReuseServedByVerdict   = "toolproc"
)

var reuseShellArgKeys = []string{"command", "cmd", "script", "shell_command"}

var reusePathArgKeys = []string{"file_path", "path", "filename", "file", "target_file"}

type reuseSeam struct {
	arm      *toolprocgate.ReuseArm
	digest   toolproc.DigestFn
	coalesce bool
}

var reuseSeams sync.Map // *Server -> *reuseSeam

func (s *Server) SetToolprocReuse(cfg toolproc.ArmedConfig, digest toolproc.DigestFn) {
	if s == nil {
		return
	}
	reuseSeams.Store(s, &reuseSeam{
		arm:      toolprocgate.NewReuseArm(cfg),
		digest:   digest,
		coalesce: cfg.CoalesceQueries,
	})
}

func (s *Server) DisarmToolprocReuse() {
	if s == nil {
		return
	}
	reuseSeams.Delete(s)
}

func (s *Server) reuseSeamOf() *reuseSeam {
	if s == nil {
		return nil
	}
	v, ok := reuseSeams.Load(s)
	if !ok {
		return nil
	}
	sm, _ := v.(*reuseSeam)
	return sm
}

func reuseRawFor(tool, args string) (string, bool) {
	var m map[string]json.RawMessage
	if json.Unmarshal([]byte(strings.TrimSpace(args)), &m) != nil {
		return "", false
	}
	str := func(keys []string) (string, bool) {
		for _, k := range keys {
			raw, ok := m[k]
			if !ok {
				continue
			}
			var v string
			if json.Unmarshal(raw, &v) != nil {
				continue
			}
			if v = strings.TrimSpace(v); v != "" {
				return v, true
			}
		}
		return "", false
	}
	if v, ok := str(reuseShellArgKeys); ok {
		return v, true
	}
	if v, ok := str(reusePathArgKeys); ok {
		if strings.ContainsAny(v, "\"'") {
			return "", false
		}
		return tool + ` "` + v + `"`, true
	}
	return "", false
}

func (sm *reuseSeam) reuseRecordFor(tool, args string, atMS, outputBytes int64) (toolproc.CallRecord, toolproc.NormalCall, bool) {
	var zeroR toolproc.CallRecord
	var zeroN toolproc.NormalCall
	if sm == nil || sm.arm == nil {
		return zeroR, zeroN, false
	}
	if vdso.IsWriteShaped(tool) {
		return zeroR, zeroN, false
	}
	raw, ok := reuseRawFor(tool, args)
	if !ok {
		return zeroR, zeroN, false
	}
	rec := toolproc.CallRecord{Tool: tool, Raw: raw, AtMS: atMS, OutputBytes: outputBytes}
	nc := toolproc.Normalize(rec, toolproc.RepeatConfig{})
	switch nc.Class {
	case toolproc.CmdImmutableRead:
		if nc.Path == "" || sm.digest == nil {
			return zeroR, zeroN, false
		}
		d := sm.digest(nc.Path)
		if d == "" {
			return zeroR, zeroN, false
		}
		rec.Digest = d
		nc = toolproc.Normalize(rec, toolproc.RepeatConfig{})
	case toolproc.CmdMutableQuery:
		if !sm.coalesce {
			return zeroR, zeroN, false
		}
	default: // idempotent write, unknown — fail-closed, never served, never retained
		return zeroR, zeroN, false
	}
	return rec, nc, true
}

func (s *Server) reuseServe(ctx context.Context, tool, args string) ([]byte, map[string]string, bool) {
	sm := s.reuseSeamOf()
	rec, nc, ok := sm.reuseRecordFor(tool, args, time.Now().UnixMilli(), 0)
	if !ok {
		return nil, nil, false
	}
	v := sm.arm.Serve(ctx, nil, rec)
	if !v.Served() {
		return nil, nil, false
	}
	meta := v.Result.Meta
	if meta == nil {
		meta = map[string]string{}
	}
	meta[ReuseIdentityMetaKey] = nc.Identity
	if v.Receipt.StaleAgeMS > 0 {
		meta["age_ms"] = strconv.FormatInt(v.Receipt.StaleAgeMS, 10)
	}
	body := resolveBytes(ctx, v.Result.Payload)
	if len(body) == 0 {
		return nil, nil, false
	}
	meta[ReuseSavedBytesMetaKey] = strconv.Itoa(len(body))
	if s.servedHitOverMaxAge(tool, meta) {
		return nil, nil, false
	}
	if _, held := ctxmmu.ScreenBytes(body); held {
		return nil, nil, false
	}
	return body, meta, true
}

func (s *Server) reuseOffer(tool, args, result string) {
	sm := s.reuseSeamOf()
	rec, _, ok := sm.reuseRecordFor(tool, args, time.Now().UnixMilli(), int64(len(result)))
	if !ok {
		return
	}
	sm.arm.Offer(rec, []byte(result))
}
