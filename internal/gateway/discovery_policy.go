package gateway

import "errors"

// DiscoveryRung is one way of locating a metrics endpoint.
type DiscoveryRung struct {
	Name string
	// Find returns an address and whether this rung found one.
	Find func() (string, bool)
}

// ErrNoDiscoveryEndpoint means no rung located an endpoint.
var ErrNoDiscoveryEndpoint = errors.New("gateway: no metrics endpoint discovered")

// DiscoverMetricsEndpoint walks the ladder in order and reports the winning rung.
func DiscoverMetricsEndpoint(ladder []DiscoveryRung) (addr, rung string, err error) {
	for _, r := range ladder {
		if r.Find == nil {
			continue
		}
		if a, ok := r.Find(); ok && a != "" {
			return a, r.Name, nil
		}
	}
	return "", "", ErrNoDiscoveryEndpoint
}
