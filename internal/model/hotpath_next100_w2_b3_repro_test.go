package model

import (
	"context"
	"errors"
	"runtime"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

func TestHotPathNext100Bug17_MTPCacheCoexistPartialPrefix(t *testing.T) {
	m := qwen35MTPEnabledSyntheticModel(t)
	promptCache := NewMTPPromptCache()
	t.Cleanup(promptCache.Clear)

	target1 := m.NewSession()
	t.Cleanup(target1.Close)
	sess1, err := NewMTPCacheCoexistSession(target1, promptCache, DefaultMTPCacheCoexistConfig())
	if err != nil {
		t.Fatalf("NewMTPCacheCoexistSession(1): %v", err)
	}
	t.Cleanup(sess1.Close)

	if _, err := sess1.PrefillWithCache([]int{0, 1, 2}); err != nil {
		t.Fatalf("PrefillWithCache(1): %v", err)
	}

	target2 := m.NewSession()
	t.Cleanup(target2.Close)
	sess2, err := NewMTPCacheCoexistSession(target2, promptCache, DefaultMTPCacheCoexistConfig())
	if err != nil {
		t.Fatalf("NewMTPCacheCoexistSession(2): %v", err)
	}
	t.Cleanup(sess2.Close)

	prompt2 := []int{0, 1, 0}
	if _, err := sess2.PrefillWithCache(prompt2); err != nil {
		t.Fatalf("PrefillWithCache(2): %v", err)
	}

	fresh := m.NewSession()
	t.Cleanup(fresh.Close)
	fresh.captureTargetHidden = true
	fresh.Prefill(prompt2)

	if target2.Cache.Len() != len(prompt2) {
		t.Fatalf("target2 cache len = %d, want %d", target2.Cache.Len(), len(prompt2))
	}
	assertQwen35MTPTargetStateEqual(t, target2, fresh)
}

type blockingCancelBackend struct {
	compute.Backend
	armed   atomic.Bool
	entered chan struct{}
	release chan struct{}
	once    sync.Once
}

func (b *blockingCancelBackend) RMSNorm(x, weight compute.Tensor, eps float32) compute.Tensor {
	if b.armed.Load() {
		b.once.Do(func() { close(b.entered) })
		<-b.release
	}
	return b.Backend.RMSNorm(x, weight, eps)
}

func TestHotPathNext100Bug18_ExecuteSessionRoundCancelRace(t *testing.T) {
	m := NewSynthetic(cfgV(32, 1, 2, 2, 16, 64))
	backend := &blockingCancelBackend{
		Backend: compute.Default(),
		entered: make(chan struct{}),
		release: make(chan struct{}),
	}
	target := m.NewSession()
	target.Backend = backend
	target.captureTargetHidden = true
	t.Cleanup(target.Close)

	pCfg := DefaultQwen38MTPPersistentConfig()
	pCfg.DisableMTP = true
	sess, err := NewQwen38MTPPersistentSession(target, pCfg)
	if err != nil {
		t.Fatalf("NewQwen38MTPPersistentSession: %v", err)
	}
	t.Cleanup(func() { _ = sess.Close() })

	prompt := []int{0, 1, 2}
	if _, err := sess.Prefill(prompt); err != nil {
		t.Fatalf("Prefill: %v", err)
	}

	mgr := NewQwen38MTPCancellationManager(Qwen38MTPBoundsConfig{
		MaxMemoryBytes: 50 * 1024 * 1024,
	})

	backend.armed.Store(true)
	ctx, cancel := context.WithCancel(context.Background())
	errCh := make(chan error, 1)
	go func() {
		_, _, err := mgr.ExecuteSessionRoundWithContext(ctx, sess)
		errCh <- err
	}()

	<-backend.entered
	cancel()
	runtime.Gosched()
	close(backend.release)

	err = <-errCh
	if !errors.Is(err, ErrMTPContextCanceled) {
		t.Fatalf("expected ErrMTPContextCanceled, got %v", err)
	}
	if gotLen := target.halKV.Len(); gotLen != len(prompt) {
		t.Fatalf("target halKV len = %d after cancel, want %d", gotLen, len(prompt))
	}
}

func TestHotPathNext100Bug19_Qwen38MTPPersistentPartialPrefix(t *testing.T) {
	m := qwen38HybridMTPEnabledSyntheticModel(t)
	promptCache := NewMTPPromptCache()
	t.Cleanup(promptCache.Clear)

	cfg := DefaultQwen38MTPPersistentConfig()
	cfg.PromptCache = promptCache

	target1 := m.NewSession()
	t.Cleanup(target1.Close)
	sess1, err := NewQwen38MTPPersistentSession(target1, cfg)
	if err != nil {
		t.Fatalf("NewQwen38MTPPersistentSession(1): %v", err)
	}
	t.Cleanup(func() { _ = sess1.Close() })

	if _, err := sess1.Prefill([]int{0, 1, 2, 3}); err != nil {
		t.Fatalf("Prefill(1): %v", err)
	}

	target2 := m.NewSession()
	t.Cleanup(target2.Close)
	sess2, err := NewQwen38MTPPersistentSession(target2, cfg)
	if err != nil {
		t.Fatalf("NewQwen38MTPPersistentSession(2): %v", err)
	}
	t.Cleanup(func() { _ = sess2.Close() })

	prompt2 := []int{0, 1, 0}
	gotLogits, err := sess2.Prefill(prompt2)
	if err != nil {
		t.Fatalf("Prefill(2): %v", err)
	}

	fresh := m.NewSession()
	t.Cleanup(fresh.Close)
	fresh.captureTargetHidden = true
	wantLogits := fresh.Prefill(prompt2)

	if target2.Cache.Len() != len(prompt2) {
		t.Fatalf("target2 cache len = %d, want %d", target2.Cache.Len(), len(prompt2))
	}
	assertQwen35MTPTargetStateEqual(t, target2, fresh)
	assertFloat32BitsEqual(t, "prefill logits", gotLogits, wantLogits)
}
