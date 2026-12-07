package main

import (
	"context"
	"encoding/json"
	"errors"
	"net"
	"net/http"
	"strings"
	"time"

	"github.com/anthony-chaudhary/fak/internal/engine"
	fakmodel "github.com/anthony-chaudhary/fak/internal/model"
)

const serveLoopsMaxBodyBytes = int64(4 << 20)

func (rt *serveRuntime) ensureLoopsControlPlane() *engine.LoopsControlPlane {
	if rt != nil && rt.loopsCP != nil {
		return rt.loopsCP
	}
	var wds *fakmodel.WeightDeltaSource
	var initialRev string
	if rt != nil && rt.inKernelModel != nil {
		wds = fakmodel.NewWeightDeltaSource(rt.inKernelModel, rt.chatBackend)
		rt.inKernelModel.SetWeightDeltaSource(wds)
		initialRev = wds.Digest()
	}
	cp := engine.NewLoopsControlPlane(initialRev, wds, nil)
	if rt != nil {
		rt.loopsCP = cp
	}
	return cp
}

// ServeLoopsHandler wraps next with Tinker/Serverless Loops HTTP primitives:
// POST /v1/fak/sample, POST /v1/fak/adapter/swap, POST /pause, and POST /resume.
func ServeLoopsHandler(next http.Handler, cp *engine.LoopsControlPlane) http.Handler {
	if cp == nil {
		return next
	}
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/v1/fak/sample":
			handleLoopsSample(w, r, cp)
			return
		case "/v1/fak/adapter/swap":
			handleLoopsAdapterSwap(w, r, cp)
			return
		case "/pause", "/v1/fak/pause":
			handleLoopsPause(w, r, cp)
			return
		case "/resume", "/v1/fak/resume":
			handleLoopsResume(w, r, cp)
			return
		case "/v1/chat/completions", "/v1/completions":
			if r.Method == http.MethodPost && cp.IsPaused() {
				writeLoopsJSONError(w, http.StatusServiceUnavailable, "SERVER_PAUSED", engine.ErrServerPaused.Error())
				return
			}
		}
		if next != nil {
			next.ServeHTTP(w, r)
			return
		}
		http.NotFound(w, r)
	})
}

func handleLoopsSample(w http.ResponseWriter, r *http.Request, cp *engine.LoopsControlPlane) {
	if r.Method != http.MethodPost {
		writeLoopsJSONError(w, http.StatusMethodNotAllowed, "METHOD_NOT_ALLOWED", "method not allowed")
		return
	}
	var req engine.SampleRequest
	dec := json.NewDecoder(http.MaxBytesReader(w, r.Body, serveLoopsMaxBodyBytes))
	if err := dec.Decode(&req); err != nil {
		writeLoopsJSONError(w, http.StatusBadRequest, "INVALID_JSON", "invalid JSON body")
		return
	}
	resp, err := cp.Sample(r.Context(), req)
	if err != nil {
		switch {
		case errors.Is(err, engine.ErrServerPaused):
			writeLoopsJSONError(w, http.StatusServiceUnavailable, "SERVER_PAUSED", err.Error())
		case errors.Is(err, engine.ErrWeightsRevMismatch):
			writeLoopsJSONError(w, http.StatusConflict, "WEIGHTS_REV_MISMATCH", err.Error())
		case errors.Is(err, engine.ErrInvalidSampleRequest):
			writeLoopsJSONError(w, http.StatusBadRequest, "INVALID_SAMPLE_REQUEST", err.Error())
		default:
			writeLoopsJSONError(w, http.StatusInternalServerError, "SAMPLE_FAILED", err.Error())
		}
		return
	}
	writeLoopsJSON(w, http.StatusOK, resp)
}

func handleLoopsAdapterSwap(w http.ResponseWriter, r *http.Request, cp *engine.LoopsControlPlane) {
	if r.Method != http.MethodPost {
		writeLoopsJSONError(w, http.StatusMethodNotAllowed, "METHOD_NOT_ALLOWED", "method not allowed")
		return
	}
	var req engine.AdapterSwapRequest
	dec := json.NewDecoder(http.MaxBytesReader(w, r.Body, serveLoopsMaxBodyBytes))
	if err := dec.Decode(&req); err != nil {
		writeLoopsJSONError(w, http.StatusBadRequest, "INVALID_JSON", "invalid JSON body")
		return
	}
	receipt, err := cp.SwapAdapter(req)
	if err != nil {
		switch {
		case errors.Is(err, engine.ErrWeightsRevMismatch):
			writeLoopsJSONError(w, http.StatusConflict, "WEIGHTS_REV_MISMATCH", err.Error())
		case errors.Is(err, engine.ErrUnsafePickleRejected):
			writeLoopsJSONError(w, http.StatusBadRequest, "UNSAFE_PICKLE_REJECTED", err.Error())
		case errors.Is(err, engine.ErrInvalidAdapterSwap):
			writeLoopsJSONError(w, http.StatusBadRequest, "INVALID_ADAPTER_SWAP", err.Error())
		default:
			writeLoopsJSONError(w, http.StatusBadRequest, "ADAPTER_SWAP_FAILED", err.Error())
		}
		return
	}
	writeLoopsJSON(w, http.StatusOK, receipt)
}

func handleLoopsPause(w http.ResponseWriter, r *http.Request, cp *engine.LoopsControlPlane) {
	if r.Method != http.MethodPost {
		writeLoopsJSONError(w, http.StatusMethodNotAllowed, "METHOD_NOT_ALLOWED", "method not allowed")
		return
	}
	writeLoopsJSON(w, http.StatusOK, cp.Pause())
}

func handleLoopsResume(w http.ResponseWriter, r *http.Request, cp *engine.LoopsControlPlane) {
	if r.Method != http.MethodPost {
		writeLoopsJSONError(w, http.StatusMethodNotAllowed, "METHOD_NOT_ALLOWED", "method not allowed")
		return
	}
	writeLoopsJSON(w, http.StatusOK, cp.Resume())
}

func writeLoopsJSON(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(v)
}

func writeLoopsJSONError(w http.ResponseWriter, status int, code, msg string) {
	writeLoopsJSON(w, status, map[string]string{
		"code":  strings.TrimSpace(code),
		"error": msg,
	})
}

func (rt *serveRuntime) serveLoopsHTTP(ctx context.Context, addr string, ln net.Listener) error {
	if ln == nil {
		var err error
		ln, err = net.Listen("tcp", addr)
		if err != nil {
			return err
		}
	}
	srv := &http.Server{
		Handler:           ServeLoopsHandler(rt.srv.Handler(), rt.ensureLoopsControlPlane()),
		ReadHeaderTimeout: 30 * time.Second,
	}
	errCh := make(chan error, 1)
	go func() {
		errCh <- srv.Serve(ln)
	}()
	select {
	case err := <-errCh:
		return err
	case <-ctx.Done():
		shutCtx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		_ = srv.Shutdown(shutCtx)
		return <-errCh
	}
}
