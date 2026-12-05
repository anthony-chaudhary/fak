package engine

import (
	"fmt"
	"net/http"
	"net/http/httptest"
	"runtime"
	"sync"
	"sync/atomic"
	"testing"
)

func newAlternatingObserverServer(t *testing.T, path, presentBody, absentBody string) *httptest.Server {
	t.Helper()
	var toggle atomic.Int64
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != path {
			http.NotFound(w, r)
			return
		}
		body := presentBody
		if toggle.Add(1)%2 == 0 {
			body = absentBody
		}
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte(body))
	}))
	t.Cleanup(srv.Close)
	return srv
}

func runCacheObserverRaceCase(t *testing.T, obs CacheCapabilityProducer, observe func() error, presentCap, absentCap CacheCapability) {
	t.Helper()
	notYet := obs.CacheCapability()
	if notYet.Verdict != CacheUnknown {
		t.Fatalf("initial Verdict = %q, want %q", notYet.Verdict, CacheUnknown)
	}

	const (
		writers = 2
		readers = 4
		iters   = 30
	)
	var (
		readersReady sync.WaitGroup
		readersWG    sync.WaitGroup
		writersWG    sync.WaitGroup
		writersDone  atomic.Bool
	)
	startWriters := make(chan struct{})
	errs := make(chan error, writers+readers)

	readersReady.Add(readers)
	for r := 0; r < readers; r++ {
		readersWG.Add(1)
		go func() {
			defer readersWG.Done()
			readersReady.Done()
			for iter := 0; iter < 64 || !writersDone.Load(); iter++ {
				got := obs.CacheCapability()
				if got != notYet && got != presentCap && got != absentCap {
					errs <- fmt.Errorf("unexpected capability %+v", got)
					return
				}
				if iter%16 == 0 {
					runtime.Gosched()
				}
			}
		}()
	}

	readersReady.Wait()
	for w := 0; w < writers; w++ {
		writersWG.Add(1)
		go func() {
			defer writersWG.Done()
			<-startWriters
			for i := 0; i < iters; i++ {
				if err := observe(); err != nil {
					errs <- err
					return
				}
			}
		}()
	}
	close(startWriters)
	writersWG.Wait()
	writersDone.Store(true)
	readersWG.Wait()
	close(errs)
	for err := range errs {
		t.Fatal(err)
	}
}

func TestHotPathNext100Bug81_CacheObserverObserveCapabilityRace(t *testing.T) {
	t.Run("vllm", func(t *testing.T) {
		const (
			presentBody = "vllm:prefix_cache_queries 40\nvllm:prefix_cache_hits 30\n"
			absentBody  = "vllm:num_requests_running 1\n"
		)
		srv := newAlternatingObserverServer(t, "/metrics", presentBody, absentBody)
		obs := NewVLLMCacheObserver(VLLMConfig{BaseURL: srv.URL + "/v1", Client: srv.Client()})
		runCacheObserverRaceCase(
			t,
			obs,
			func() error {
				_, err := obs.Observe(t.Context())
				return err
			},
			ObserveVLLMPrefixCache(presentBody).Capability(),
			ObserveVLLMPrefixCache(absentBody).Capability(),
		)
	})

	t.Run("sglang", func(t *testing.T) {
		const (
			presentBody = "sglang:cache_hit_rate 0.75\n"
			absentBody  = "sglang:num_running_reqs 1\n"
		)
		srv := newAlternatingObserverServer(t, "/metrics", presentBody, absentBody)
		obs := NewSGLangCacheObserver(SGLangConfig{BaseURL: srv.URL, Client: srv.Client()})
		runCacheObserverRaceCase(
			t,
			obs,
			func() error {
				_, err := obs.Observe(t.Context())
				return err
			},
			ObserveSGLangRadixCache(presentBody).Capability(),
			ObserveSGLangRadixCache(absentBody).Capability(),
		)
	})

	t.Run("llama", func(t *testing.T) {
		const (
			presentBody = `[{"id":0,"state":0,"n_past":128,"cache_tokens":96}]`
			absentBody  = `[]`
		)
		srv := newAlternatingObserverServer(t, "/slots", presentBody, absentBody)
		presentSig, err := decodeLlamaSlots([]byte(presentBody))
		if err != nil {
			t.Fatalf("decodeLlamaSlots(present): %v", err)
		}
		absentSig, err := decodeLlamaSlots([]byte(absentBody))
		if err != nil {
			t.Fatalf("decodeLlamaSlots(absent): %v", err)
		}
		obs := NewLlamaCacheObserver(LlamaConfig{BaseURL: srv.URL, Client: srv.Client()})
		runCacheObserverRaceCase(
			t,
			obs,
			func() error {
				_, err := obs.Observe(t.Context())
				return err
			},
			presentSig.Capability(),
			absentSig.Capability(),
		)
	})
}
