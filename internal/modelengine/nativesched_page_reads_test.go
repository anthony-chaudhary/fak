package modelengine

import (
	"strconv"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/model"
)

// fak-test:justify why=contract when=changed:internal/modelengine/nativesched_page_reads.go
// fak-test:runtime fast est=50ms lane=default
func TestNativeDenseReadmissionPublishesPageReadWindow(t *testing.T) {
	s := NewNativeScheduler(model.NewSynthetic(SyntheticConfig()))
	defer s.Close()
	s.SetKVPreemptionPolicy(NativePreemptionPolicy{Mode: NativePreemptSwap, MaxBlocks: 8, BlockTokens: 4})
	prompt := []int{3, 7, 11, 5}
	ln := nativeSchedulerQwenReadmitLane(t, s, prompt, 2)
	defer ln.cancel()
	if err := s.preemptLaneLocked(ln); err != nil {
		t.Fatal(err)
	}
	s.readmitPreemptedLocked()
	if ln.sess == nil || s.KVPreemptionStats().Readmitted != 1 {
		t.Fatal("missing dense readmission")
	}
	ln.finish(assembleSyscallResult(ln.ctx, "read_file", EngineID, "test", len(prompt), ln.gen, nil), nil)
	reply, err := ln.Result()
	if err != nil || reply == nil {
		t.Fatal(err)
	}
	count := func(key string) int64 {
		v, e := strconv.ParseInt(reply.Meta[key], 10, 64)
		if e != nil {
			t.Fatalf("missing %s: %v", key, e)
		}
		return v
	}
	owned, read, unread := count("kv_restore_owned_bytes_sum"), count("kv_restore_payload_bytes_read"), count("kv_restore_unread_bytes_sum")
	if count("kv_restore_windows") != 1 || count("kv_restore_untouched_blocks_sum") != 0 || read <= 0 || unread <= 0 || owned != read+unread {
		t.Fatalf("inconsistent dense restore: %v", reply.Meta)
	}
}
