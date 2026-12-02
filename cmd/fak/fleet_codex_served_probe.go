package main

import (
	"context"
	"errors"
	"sync"
	"time"

	"github.com/anthony-chaudhary/fak/internal/dispatchtick"
	"github.com/anthony-chaudhary/fak/internal/fleetaccounts"
)

// fleetCodexServedProbeBudget bounds the live served-list probe; it mirrors the worker
// preflight budget (12s) without naming that constant here.
const fleetCodexServedProbeBudget = 12 * time.Second

// #14506: the offer-time default check reads the credential's live app-server model/list
// (the same probe worker preflight uses), not the possibly stale models_cache.json.
func init() {
	fleetaccounts.CodexModelServedList = fleetCodexModelServedList
}

var fleetCodexServedCache = struct {
	sync.Mutex
	byDir map[string][]string
}{byDir: map[string][]string{}}

func fleetCodexModelServedList(dir string) ([]string, error) {
	fleetCodexServedCache.Lock()
	defer fleetCodexServedCache.Unlock()
	if models, ok := fleetCodexServedCache.byDir[dir]; ok {
		return models, nil
	}
	ctx, cancel := context.WithTimeout(context.Background(), fleetCodexServedProbeBudget)
	defer cancel()
	obs, err := runDispatchCodexAppServerPreflight(ctx, dispatchWorkerPreflightRequest{
		Backend: "codex",
		Account: dispatchtick.Account{Dir: dir},
	})
	if err != nil {
		return nil, err
	}
	if len(obs.Models) == 0 {
		return nil, errors.New("codex app-server returned no served models")
	}
	fleetCodexServedCache.byDir[dir] = obs.Models
	return obs.Models, nil
}
