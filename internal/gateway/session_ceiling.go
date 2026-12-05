package gateway

import (
	"context"
	"fmt"
	"os"
	"strconv"
	"strings"
)

const ReasonSessionCeilingSaturated = "SESSION_CEILING_SATURATED"

const envMaxSessions = "FAK_MAX_SESSIONS"

type SessionSaturation struct {
	Ceiling  int     `json:"ceiling"`
	Live     int     `json:"live"`
	Ratio    float64 `json:"ratio"`    // live/ceiling in [0,1+]; 0 when unbounded
	Headroom int     `json:"headroom"` // ceiling-live, floored at 0; 0 when unbounded
	Bounded  bool    `json:"bounded"`
}

func sessionSaturation(live, ceiling int) SessionSaturation {
	if live < 0 {
		live = 0
	}
	if ceiling <= 0 {
		return SessionSaturation{Live: live, Bounded: false}
	}
	headroom := ceiling - live
	if headroom < 0 {
		headroom = 0
	}
	return SessionSaturation{
		Ceiling:  ceiling,
		Live:     live,
		Ratio:    float64(live) / float64(ceiling),
		Headroom: headroom,
		Bounded:  true,
	}
}

func (sat SessionSaturation) admitNewSession(resident bool) bool {
	if !sat.Bounded || resident {
		return true
	}
	return sat.Live < sat.Ceiling
}

func configuredSessionCeiling() int {
	raw := strings.TrimSpace(os.Getenv(envMaxSessions))
	if raw == "" {
		return 0
	}
	n, err := strconv.Atoi(raw)
	if err != nil || n < 0 {
		return 0
	}
	return n
}

func (s *Server) sessionSaturationNow(ctx context.Context) SessionSaturation {
	ceiling := configuredSessionCeiling()
	if ceiling <= 0 || s.listSessions == nil {
		return SessionSaturation{Bounded: false}
	}
	return sessionSaturation(len(s.listSessions(ctx)), ceiling)
}

func (s *Server) sessionCeilingRefusal(ctx context.Context, trace string) *SessionState {
	ceiling := configuredSessionCeiling()
	if ceiling <= 0 || trace == "" || s.listSessions == nil {
		return nil
	}
	live := s.listSessions(ctx)
	resident := false
	for _, st := range live {
		if st.TraceID == trace {
			resident = true
			break
		}
	}
	if sessionSaturation(len(live), ceiling).admitNewSession(resident) {
		return nil
	}
	return &SessionState{TraceID: trace, Reason: ReasonSessionCeilingSaturated}
}

func (s *Server) writeSessionSaturationMetrics(b *strings.Builder) {
	sat := s.sessionSaturationNow(context.Background())
	if !sat.Bounded {
		return
	}
	writeHelpType(b, "fak_gateway_session_ceiling",
		"Configured maximum concurrent governed sessions the deployment holds (#3425, FAK_MAX_SESSIONS). Absent entirely when unbounded (no ceiling configured).",
		"gauge")
	fmt.Fprintf(b, "fak_gateway_session_ceiling %d\n", sat.Ceiling)
	writeHelpType(b, "fak_gateway_sessions_live",
		"Live governed sessions counted against the configured ceiling (read-time fold of the session registry, the same source as fak_sessions).",
		"gauge")
	fmt.Fprintf(b, "fak_gateway_sessions_live %d\n", sat.Live)
	writeHelpType(b, "fak_gateway_session_saturation",
		"Deployment session saturation: live governed sessions / configured ceiling, in [0,1+]. At/past 1.0 a NEW session is backpressured with SESSION_CEILING_SATURATED; in-flight loops are never sacrificed. Watch it to size a host and to scale out before saturation degrades the loops already in flight.",
		"gauge")
	fmt.Fprintf(b, "fak_gateway_session_saturation %s\n", promFloat(sat.Ratio))
}
