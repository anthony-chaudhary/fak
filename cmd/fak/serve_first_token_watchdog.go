package main

import (
	"fmt"
	"os"
	"strconv"
	"strings"
	"time"

	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/internal/compute"
	"github.com/anthony-chaudhary/fak/internal/ggufload"
)

const firstTokenWatchdogSourceExpertLRU agent.FirstTokenWatchdogSource = "expert-lru default"

// inkling2ExpertsHostBound reports a non-Metal Inkling-2 serve whose routed experts read from host memory.
func (rt *serveRuntime) inkling2ExpertsHostBound() bool {
	if rt == nil || rt.inkling2MaxPromptTokens <= 0 || rt.inkling2Metal {
		return false
	}
	return rt.inkling2HostBoundExperts || ggufload.Inkling2ExpertLRUExplicitOn()
}

// serveChatDecodesOnCPU reports whether the served chat is the in-kernel planner decoding on
// the CPU backend: a pure in-kernel chat (model + tokenizer loaded, no proxy upstream) with
// no compute-HAL device backend and no Apple-Silicon Metal forward. A nil backend is the
// CPU floor resolveServeBackendSelection returns for an explicit or defaulted "cpu".
func serveChatDecodesOnCPU(pureInKernelChat bool, backend compute.Backend, useMetal bool) bool {
	return pureInKernelChat && backend == nil && !useMetal
}

// servesPureInKernelChat reports whether every chat turn decodes in-kernel: a model and
// tokenizer are resident and no --base-url / --replica-base-url proxies turns upstream.
func (rt *serveRuntime) servesPureInKernelChat(sf *serveFlags) bool {
	if rt == nil || rt.inKernelModel == nil || rt.inKernelTok == nil || sf == nil {
		return false
	}
	if sf.baseURL != nil && strings.TrimSpace(*sf.baseURL) != "" {
		return false
	}
	return len(sf.replicaBaseURLs.Values()) == 0
}

// servesProxyUpstream reports whether chat turns are proxied to an upstream engine through
// --base-url or --replica-base-url.
func servesProxyUpstream(sf *serveFlags) bool {
	if sf == nil {
		return false
	}
	if sf.baseURL != nil && strings.TrimSpace(*sf.baseURL) != "" {
		return true
	}
	return len(sf.replicaBaseURLs.Values()) > 0
}

// serveProxyTimeoutFloorS is the upstream HTTP and response-write deadline, in seconds, that a
// proxying serve raises its defaults to. A buffered agent turn is written only after the
// upstream finishes the whole completion, and a local engine can need well over a minute for
// one turn, so the 60 s planner and 90 s write defaults cut legitimate turns off. It is the
// floor `fak guard` already applies to a wrapped session.
const serveProxyTimeoutFloorS = guardTimeoutFloorS

// ensureServeProxyTimeoutFloors raises FAK_PLANNER_TIMEOUT_S and FAK_HTTP_WRITE_TIMEOUT_S to
// serveProxyTimeoutFloorS for a proxying serve before any planner or listener reads them. An
// operator-set value, including an explicit 0, is never changed.
func ensureServeProxyTimeoutFloors(sf *serveFlags) {
	if !servesProxyUpstream(sf) {
		return
	}
	for _, name := range []string{"FAK_PLANNER_TIMEOUT_S", "FAK_HTTP_WRITE_TIMEOUT_S"} {
		if strings.TrimSpace(os.Getenv(name)) == "" {
			_ = os.Setenv(name, strconv.Itoa(serveProxyTimeoutFloorS))
		}
	}
}

// resolveServeFirstTokenWatchdog resolves the buffered first-token watchdog window for the
// chat backend this serve resolved and records the effective window and its source as a
// startup message, so an operator can see why a slow first token was (or was not) cut off.
// A CPU-backend in-kernel chat, a device-backend in-kernel chat under --cpu-offload-experts
// (host-bound prefill) and a proxied upstream default to
// agent.CPUBackendFirstTokenWatchdogTimeout; an explicit FAK_STREAM_STALL_TIMEOUT_S still
// wins; every other deployment keeps the default. A proxied buffered turn produces nothing
// before the upstream completes it, so the stream-idle default would cap the whole turn at
// 60 s, below the planner timeout that already bounds the upstream call.
const firstTokenWatchdogSourceEnv agent.FirstTokenWatchdogSource = "env"

func parseServeFirstTokenWatchdogEnv() time.Duration {
	raw := strings.TrimSpace(os.Getenv("FAK_STREAM_STALL_TIMEOUT_S"))
	if raw == "" {
		return 0
	}
	secs, err := strconv.Atoi(raw)
	if err != nil || secs <= 0 {
		return 0
	}
	return time.Duration(secs) * time.Second
}

func (rt *serveRuntime) resolveServeFirstTokenWatchdog(sf *serveFlags) time.Duration {
	inKernel := rt.servesPureInKernelChat(sf)
	cpu := serveChatDecodesOnCPU(inKernel, rt.chatBackend, rt.useMetal)
	offload := inKernel && sf.cpuOffloadExperts != nil && *sf.cpuOffloadExperts
	window, source := agent.ResolveFirstTokenWatchdogExplicitHostBound(parseServeFirstTokenWatchdogEnv(), cpu, offload)
	if source == agent.FirstTokenWatchdogSourceExplicit {
		source = firstTokenWatchdogSourceEnv
	}
	if source == agent.FirstTokenWatchdogSourceDefault && servesProxyUpstream(sf) {
		window, source = agent.CPUBackendFirstTokenWatchdogTimeout, agent.FirstTokenWatchdogSourceProxyUpstream
	}
	if w := rt.inkling2PrefillWindow(); source == agent.FirstTokenWatchdogSourceDefault && w > window {
		window = w
		if rt.inkling2Metal {
			source = agent.FirstTokenWatchdogSourceMetalContext
		} else {
			source = firstTokenWatchdogSourceCUDAContext
		}
	}
	if source != firstTokenWatchdogSourceEnv && rt.inkling2ExpertsHostBound() && window < agent.CPUBackendFirstTokenWatchdogTimeout {
		window, source = agent.CPUBackendFirstTokenWatchdogTimeout, firstTokenWatchdogSourceExpertLRU
	}
	rt.addStartupMessage(newServeStartupMessage("serve", "first-token-watchdog", "info",
		fmt.Sprintf("buffered first-token watchdog window %s (source: %s)", window, source)))
	return window
}

// inkling2MetalPrefillFloorTokPerS is a pessimistic Inkling-2 Metal prefill
// rate: a full-context prompt arrives cold, and under serve the prefill chunk
// can drop to 512 rows, so a 32k prompt needs minutes before its first token.
const inkling2MetalPrefillFloorTokPerS = 100

// inkling2CUDAPrefillFloorTokPerS is a pessimistic Inkling-2 CUDA prefill rate
// for long contexts (64k-128k) where cold expert layers may spill over PCIe
// (~281 tok/s measured at 128k on RTX 5080), so a cold 64k-128k prompt needs
// several minutes before its first token while short contexts fit in 60s.
const inkling2CUDAPrefillFloorTokPerS = 250

// firstTokenWatchdogSourceCUDAContext names the startup-message source when a
// CUDA Inkling-2 serve scales its first-token window for long-context prefill.
const firstTokenWatchdogSourceCUDAContext agent.FirstTokenWatchdogSource = "cuda-context default"

// servesInkling2CUDA reports whether the runtime serves an Inkling-2 model on
// the CUDA backend (non-Metal with a resolved CUDA compute backend).
func (rt *serveRuntime) servesInkling2CUDA() bool {
	return rt != nil && !rt.inkling2Metal && rt.chatBackend != nil && strings.EqualFold(rt.chatBackend.Name(), "cuda")
}

// inkling2PrefillWindow is how long a cold prompt filling the served Metal or
// CUDA Inkling-2 context may take to its first token at the backend floor rate,
// or zero when no Metal/CUDA Inkling-2 model is served or the default window
// already covers it.
func (rt *serveRuntime) inkling2PrefillWindow() time.Duration {
	if rt == nil || rt.inkling2MaxPromptTokens <= 0 {
		return 0
	}
	var floorTokPerS int
	switch {
	case rt.inkling2Metal:
		floorTokPerS = inkling2MetalPrefillFloorTokPerS
	case rt.servesInkling2CUDA():
		floorTokPerS = inkling2CUDAPrefillFloorTokPerS
	default:
		return 0
	}
	w := time.Duration(rt.inkling2MaxPromptTokens/floorTokPerS) * time.Second
	if w <= inkling2ServeIdleDefault {
		return 0
	}
	return min(w, agent.CPUBackendFirstTokenWatchdogTimeout)
}

// ensureServeInkling2WriteTimeout lifts the HTTP write deadline for an
// Inkling-2 serve when FAK_HTTP_WRITE_TIMEOUT_S is unset. Its planner is a local
// model the gateway does not classify as in-kernel, so it would get the 90s
// proxy deadline, while a buffered turn is written only after its whole prefill
// and decode, which a long context stretches to minutes.
func (rt *serveRuntime) ensureServeInkling2WriteTimeout() {
	if rt == nil || rt.inkling2Planner == nil {
		return
	}
	if strings.TrimSpace(os.Getenv("FAK_HTTP_WRITE_TIMEOUT_S")) == "" {
		_ = os.Setenv("FAK_HTTP_WRITE_TIMEOUT_S", "0")
	}
}

// inkling2ServeIdleDefault mirrors the agent's 60s stream idle default, which
// a short context's prefill already fits.
const inkling2ServeIdleDefault = 60 * time.Second
