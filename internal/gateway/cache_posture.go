package gateway

import (
	"encoding/json"
	"net/http"
	"strings"
	"sync"
	"time"
)

const (
	ephemeralCacheTTLWindow = 5 * time.Minute
	oneHourCacheTTLWindow   = 60 * time.Minute
	cachePostureMaxSessions = 1024
	ephemeralWriteCostMult  = 1.25
	oneHourWriteCostMult    = 2.00
	cacheReadCostMult       = 0.10
)

// CacheTTLPosture names the prompt-cache TTL posture selected for a session.
type CacheTTLPosture string

const (
	CacheTTLEphemeral CacheTTLPosture = "ephemeral"
	CacheTTL1H        CacheTTLPosture = "1h"
)

// CacheTTLDecision records the selected TTL posture and its inter-arrival basis.
type CacheTTLDecision struct {
	Posture      CacheTTLPosture
	InterArrival time.Duration
	Observed     bool
	Reason       string
}

type sessionArrivalState struct {
	lastSeen     time.Time
	smoothedGap  time.Duration
	observations int
}

// CachePostureAdvisor tracks per-session inter-arrival rates and selects
// between ephemeral (5m) and 1-hour prompt-cache TTL postures to minimize net
// cache write+read cost.
type CachePostureAdvisor struct {
	mu       sync.Mutex
	sessions map[string]sessionArrivalState
}

// NewCachePostureAdvisor creates a bounded session inter-arrival tracker.
func NewCachePostureAdvisor() *CachePostureAdvisor {
	return &CachePostureAdvisor{sessions: make(map[string]sessionArrivalState)}
}

var (
	serverCachePostureMu sync.Mutex
	serverCachePostures  = make(map[*Server]*CachePostureAdvisor)
)

func cachePostureAdvisorForServer(s *Server) *CachePostureAdvisor {
	if s == nil {
		return nil
	}
	serverCachePostureMu.Lock()
	defer serverCachePostureMu.Unlock()
	if adv, ok := serverCachePostures[s]; ok {
		return adv
	}
	adv := NewCachePostureAdvisor()
	serverCachePostures[s] = adv
	return adv
}

// Observe records a request arrival for sessionKey at now and returns the
// cost-optimal prompt-cache TTL posture.
func (a *CachePostureAdvisor) Observe(sessionKey string, now time.Time) CacheTTLDecision {
	key := strings.TrimSpace(sessionKey)
	if a == nil || key == "" {
		return CacheTTLDecision{Posture: CacheTTLEphemeral, Reason: "no_session_key"}
	}
	a.mu.Lock()
	defer a.mu.Unlock()

	st, ok := a.sessions[key]
	if !ok {
		if len(a.sessions) >= cachePostureMaxSessions {
			var oldestKey string
			var oldest time.Time
			first := true
			for k, v := range a.sessions {
				if first || v.lastSeen.Before(oldest) {
					oldestKey, oldest, first = k, v.lastSeen, false
				}
			}
			delete(a.sessions, oldestKey)
		}
		a.sessions[key] = sessionArrivalState{lastSeen: now, observations: 1}
		return CacheTTLDecision{Posture: CacheTTLEphemeral, Reason: "cold_first_turn"}
	}

	gap := now.Sub(st.lastSeen)
	if gap < 0 {
		gap = 0
	}
	smoothed := gap
	if st.observations > 1 && st.smoothedGap > 0 {
		// EMA (alpha=0.5) dampens single-turn jitter while adapting quickly.
		smoothed = (st.smoothedGap + gap) / 2
	}
	st.lastSeen = now
	st.smoothedGap = smoothed
	st.observations++
	a.sessions[key] = st

	return SelectCacheTTLPosture(smoothed)
}

// SelectCacheTTLPosture picks 1h TTL when inter-arrival falls between the 5m
// ephemeral expiry and the 1h horizon, and ephemeral otherwise.
func SelectCacheTTLPosture(interArrival time.Duration) CacheTTLDecision {
	if interArrival > ephemeralCacheTTLWindow && interArrival <= oneHourCacheTTLWindow {
		return CacheTTLDecision{
			Posture:      CacheTTL1H,
			InterArrival: interArrival,
			Observed:     true,
			Reason:       "inter_arrival_exceeds_5m_ephemeral",
		}
	}
	reason := "inter_arrival_within_5m_ephemeral"
	if interArrival > oneHourCacheTTLWindow {
		reason = "inter_arrival_exceeds_1h_horizon"
	}
	return CacheTTLDecision{
		Posture:      CacheTTLEphemeral,
		InterArrival: interArrival,
		Observed:     true,
		Reason:       reason,
	}
}

// EstimateNetCacheCost returns normalized multi-turn cache cost (in base input
// token-equivalents) for turns separated by interArrival under posture.
func EstimateNetCacheCost(posture CacheTTLPosture, interArrival time.Duration, turns int) float64 {
	if turns <= 0 {
		return 0
	}
	if posture == CacheTTL1H {
		if interArrival <= oneHourCacheTTLWindow {
			return oneHourWriteCostMult + float64(turns-1)*cacheReadCostMult
		}
		return float64(turns) * oneHourWriteCostMult
	}
	if interArrival <= ephemeralCacheTTLWindow {
		return ephemeralWriteCostMult + float64(turns-1)*cacheReadCostMult
	}
	return float64(turns) * ephemeralWriteCostMult
}

// ApplyDynamicCachePosture updates the server's live 1h TTL posture from the
// observed session inter-arrival rate.
func (s *Server) ApplyDynamicCachePosture(sessionKey string, now time.Time) CacheTTLDecision {
	if s == nil {
		return CacheTTLDecision{Posture: CacheTTLEphemeral, Reason: "nil_server"}
	}
	advisor := cachePostureAdvisorForServer(s)
	decision := advisor.Observe(sessionKey, now)
	s.cacheTTL1H.Store(decision.Posture == CacheTTL1H)
	return decision
}

type cachePostureResponse struct {
	Mode string `json:"mode"`
}

func (s *Server) handleFakCachePosture(w http.ResponseWriter, r *http.Request) {
	if r.URL.Path != "/v1/fak/cache/posture" {
		http.NotFound(w, r)
		return
	}
	if r.Method == http.MethodGet {
		writeCachePosture(w, s.cacheTTL1H.Load())
		return
	}
	if r.Method != http.MethodPost {
		w.Header().Set("Allow", "GET, POST")
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
		return
	}

	var req cachePostureResponse
	dec := json.NewDecoder(http.MaxBytesReader(w, r.Body, maxBody))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&req); err != nil {
		http.Error(w, "invalid cache posture body", http.StatusBadRequest)
		return
	}
	var next bool
	switch strings.ToLower(strings.TrimSpace(req.Mode)) {
	case "on":
		next = true
	case "off":
		next = false
	default:
		http.Error(w, `mode must be "on" or "off"; "auto" is launch-resolved`, http.StatusBadRequest)
		return
	}
	prior := s.cacheTTL1H.Swap(next)
	s.logf("fak gateway: managed-cache posture %s->%s", cachePostureMode(prior), cachePostureMode(next))
	writeCachePosture(w, next)
}

func writeCachePosture(w http.ResponseWriter, active bool) {
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(cachePostureResponse{Mode: cachePostureMode(active)})
}

func cachePostureMode(active bool) string {
	if active {
		return "on"
	}
	return "off"
}
