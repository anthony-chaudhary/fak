package gateway

import (
	"errors"
	"net/http"
	"strings"

	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/internal/modelroute"
)

const invalidServiceTierCode = "invalid_service_tier"

var errInvalidServiceTier = errors.New("service_tier must be one of auto, default, standard, scale, priority, fast, flex")

type clientServiceTier struct {
	Present bool
	Mode    modelroute.ServiceMode
	// RequestedFlex records a flex request; flex is accepted but served standard.
	RequestedFlex bool
}

func parseClientServiceTier(raw string) (clientServiceTier, error) {
	if raw == "" {
		return clientServiceTier{Mode: modelroute.ServiceModeStandard}, nil
	}
	tier := clientServiceTier{Present: true, Mode: modelroute.ServiceModeStandard}
	switch strings.ToLower(strings.TrimSpace(raw)) {
	case "auto", "default", "standard", "scale":
	case "priority", "fast":
		tier.Mode = modelroute.ServiceModeFast
	case "flex":
		tier.RequestedFlex = true
	default:
		return clientServiceTier{}, errInvalidServiceTier
	}
	return tier, nil
}

func rejectInvalidServiceTier(w http.ResponseWriter, raw string) bool {
	if _, err := parseClientServiceTier(raw); err != nil {
		writeErrCode(w, http.StatusBadRequest, invalidServiceTierCode, err.Error())
		return true
	}
	return false
}

func (t clientServiceTier) appendSampleOpt(opts []agent.SampleOpt) []agent.SampleOpt {
	if !t.Present {
		return opts
	}
	return append(opts, agent.WithServiceTier(t.Mode))
}

func (t clientServiceTier) echo(realized modelroute.ServiceMode) string {
	if !t.Present {
		return ""
	}
	mode := t.Mode
	if realized == modelroute.ServiceModeStandard || realized == modelroute.ServiceModeFast {
		mode = realized
	}
	if mode == modelroute.ServiceModeFast {
		return "priority"
	}
	return "default"
}
