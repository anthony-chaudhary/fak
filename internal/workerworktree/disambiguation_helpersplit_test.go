package workerworktree

import (
	"context"
	"fmt"
	"strings"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/conceptcatalog"
	"github.com/anthony-chaudhary/fak/internal/conceptcatalog/scorecard"
)

func installMultiTreeDisambiguationFixture(t *testing.T, trees map[string]map[string]string) {
	t.Helper()
	oldResolve := resolveDisambiguationTree
	oldList := listDisambiguationTree
	oldRead := readDisambiguationObject
	oldCacheRoot := disambiguationCacheRoot
	t.Cleanup(func() {
		resolveDisambiguationTree = oldResolve
		listDisambiguationTree = oldList
		readDisambiguationObject = oldRead
		disambiguationCacheRoot = oldCacheRoot
	})
	cacheDir := t.TempDir()
	disambiguationCacheRoot = func(string) (string, error) {
		return cacheDir, nil
	}
	resolveDisambiguationTree = func(_ context.Context, _ string, tree string) (string, error) {
		if _, ok := trees[tree]; !ok {
			return "", fmt.Errorf("unknown tree %q", tree)
		}
		return tree, nil
	}
	listDisambiguationTree = func(_ context.Context, _ string, tree string) ([]byte, error) {
		blobs, ok := trees[tree]
		if !ok {
			return nil, fmt.Errorf("unknown tree %q", tree)
		}
		var listing strings.Builder
		for p, body := range blobs {
			oid := fmt.Sprintf("oid:%s:%s:%d", tree, p, len(body))
			fmt.Fprintf(&listing, "100644 blob %s %d\t%s\x00", oid, len(body), p)
		}
		return []byte(listing.String()), nil
	}
	readDisambiguationObject = func(_ context.Context, _ string, objectID string) ([]byte, error) {
		for tree, blobs := range trees {
			for p, body := range blobs {
				oid := fmt.Sprintf("oid:%s:%s:%d", tree, p, len(body))
				if oid == objectID {
					return []byte(body), nil
				}
			}
		}
		return nil, fmt.Errorf("unknown object %q", objectID)
	}
}

func cloneTreeBlobs(src map[string]string) map[string]string {
	dst := make(map[string]string, len(src))
	for k, v := range src {
		dst[k] = v
	}
	return dst
}

func makeFreshRouteCatalogTree(t *testing.T, routerSrc string) map[string]string {
	t.Helper()
	blobs := map[string]string{
		"tools/concept_disambiguation_scorecard.py": "# contract\n",
		"tools/concept_disambiguation_scorecard.data/_meta.json": `{
  "schema": "fak-concept-disambiguation-scorecard.data/1",
  "meta": {"as_of": "2026-12-01", "fak_version": "0.50.0"},
  "families": [
    {"id": "route", "min_files": 2, "roots": ["route"], "ignore": [], "exclude": []}
  ]
}`,
		"tools/concept_disambiguation_scorecard.data/rows-route.json": `{
  "rows": [
    {
      "id": "route.replica-router",
      "canonical": "ReplicaRouter",
      "family": "route",
      "grounding": "ReplicaRouter",
      "grounding_kind": "symbol",
      "aliases": [],
      "definition": "Routes inference requests across replicas.",
      "distinct_from": ["RouteTable"],
      "doc": "docs/glossary.md#replicarouter",
      "status": "shipped"
    },
    {
      "id": "route.route-table",
      "canonical": "RouteTable",
      "family": "route",
      "grounding": "RouteTable",
      "grounding_kind": "symbol",
      "aliases": [],
      "definition": "Tracks active replica endpoints.",
      "distinct_from": ["ReplicaRouter"],
      "doc": "docs/glossary.md#routetable",
      "status": "shipped"
    }
  ]
}`,
		"docs/glossary.md":                     "# Glossary\n\n## ReplicaRouter\n\n## RouteTable\n",
		"internal/engine/replica_router.go":    routerSrc,
		"internal/engine/route_table.go":       "package engine\n\ntype RouteTable struct{}\n\nfunc useRouter(r *ReplicaRouter, rt *RouteTable) {}\n",
		"internal/gateway/gateway_endpoint.go": "package gateway\n\nfunc ping() {}\n",
	}
	corpus := &disambiguationMemCorpus{
		files:    make(map[string][]byte, len(blobs)),
		allPaths: make(map[string]bool, len(blobs)),
		allDirs:  make(map[string]bool),
	}
	for p, body := range blobs {
		corpus.files[p] = []byte(body)
		corpus.allPaths[p] = true
		for dir := p; strings.Contains(dir, "/"); {
			dir = dir[:strings.LastIndex(dir, "/")]
			corpus.allDirs[dir] = true
		}
	}
	data, loadErr := loadDisambiguationDataInMemory(corpus)
	if loadErr != "" {
		t.Fatalf("load fixture data: %s", loadErr)
	}
	tree := loadDisambiguationTreeInMemory(corpus)
	payload := scorecard.BuildPayload("", data, tree, "")
	docs, err := payload.DocFolder("")
	if err != nil {
		t.Fatalf("render fixture docs: %v", err)
	}
	blobs[conceptcatalog.GeneratedReadme] = string(docs["README.md"])
	blobs[conceptcatalog.GeneratedIndex] = string(docs["INDEX.md"])
	return blobs
}

func runHelperSplitVerify(t *testing.T, before, post map[string]string) (*DisambiguationWitnesses, bool) {
	t.Helper()
	installMultiTreeDisambiguationFixture(t, map[string]map[string]string{
		"HEAD":      before,
		"post-tree": post,
	})
	receipt := DisambiguationTimeoutReceipt{
		DefaultTimeoutMS:   int64((30 * time.Second).Milliseconds()),
		EffectiveTimeoutMS: int64((30 * time.Second).Milliseconds()),
		RecoveryMode:       disambiguationRecoveryDefault,
	}
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	return verifyWithinDeadline(ctx, "/repo", "/wt", "post-tree", receipt)
}

func TestVerifyWithinDeadlineAllowsSamePackageHelperSplit(t *testing.T) {
	before := makeFreshRouteCatalogTree(t, `package engine

type ReplicaRouter struct{}

type routeSlotState struct{ score int }

func (r *ReplicaRouter) Select() int {
	return scoreRouteSlot(routeSlotState{score: 1})
}

func scoreRouteSlot(s routeSlotState) int {
	return s.score
}
`)
	post := cloneTreeBlobs(before)
	post["internal/engine/replica_router.go"] = `package engine

type ReplicaRouter struct{}

func (r *ReplicaRouter) Select() int {
	return scoreRouteSlot(routeSlotState{score: 1})
}
`
	post["internal/engine/replica_router_helpers.go"] = `package engine

type routeSlotState struct{ score int }

func scoreRouteSlot(s routeSlotState) int {
	return s.score
}
`
	witnesses, ok := runHelperSplitVerify(t, before, post)
	if !ok {
		t.Fatalf("expected same-package helper split to pass, got before=%+v post=%+v", witnesses.Before, witnesses.PostApply)
	}
	if witnesses.Before.CoverageDebt != 0 {
		t.Fatalf("expected clean baseline coverage_debt=0, got %d", witnesses.Before.CoverageDebt)
	}
	if witnesses.PostApply.CoverageDebt <= witnesses.Before.CoverageDebt {
		t.Fatalf("fixture did not trigger raw coverage_debt increase: before=%d post=%d", witnesses.Before.CoverageDebt, witnesses.PostApply.CoverageDebt)
	}
	if !strings.Contains(witnesses.PostApply.Detail, "reconciled same-package helper split") ||
		!strings.Contains(witnesses.PostApply.Detail, "internal/engine/replica_router_helpers.go->internal/engine/replica_router.go") {
		t.Fatalf("unexpected reconciliation detail: %q", witnesses.PostApply.Detail)
	}
}

func TestVerifyWithinDeadlineAllowsHelperSplitMovingExistingExport(t *testing.T) {
	before := makeFreshRouteCatalogTree(t, `package engine

type ReplicaRouter struct{}

func (r *ReplicaRouter) SelectRoute() int {
	return scoreRouteSlot()
}

func scoreRouteSlot() int {
	return 1
}
`)
	post := cloneTreeBlobs(before)
	post["internal/engine/replica_router.go"] = `package engine

type ReplicaRouter struct{}

func (r *ReplicaRouter) run() int {
	return r.SelectRoute()
}
`
	post["internal/engine/replica_router_helpers.go"] = `package engine

func (r *ReplicaRouter) SelectRoute() int {
	return scoreRouteSlot()
}

func scoreRouteSlot() int {
	return 1
}
`
	witnesses, ok := runHelperSplitVerify(t, before, post)
	if !ok {
		t.Fatalf("expected helper split moving existing exported method to pass, got before=%+v post=%+v", witnesses.Before, witnesses.PostApply)
	}
}

func TestVerifyWithinDeadlineRejectsHelperSplitIntroducingNewExport(t *testing.T) {
	before := makeFreshRouteCatalogTree(t, `package engine

type ReplicaRouter struct{}

func (r *ReplicaRouter) Select() int {
	return 1
}
`)
	post := cloneTreeBlobs(before)
	post["internal/engine/replica_router.go"] = `package engine

type ReplicaRouter struct{}

func (r *ReplicaRouter) Select() int {
	var c SuperRouteCache
	return c.Hits
}
`
	post["internal/engine/replica_router_helpers.go"] = `package engine

type SuperRouteCache struct{ Hits int }
`
	witnesses, ok := runHelperSplitVerify(t, before, post)
	if ok {
		t.Fatalf("expected helper split introducing new exported type to be rejected, got post=%+v", witnesses.PostApply)
	}
}

func TestVerifyWithinDeadlineRejectsUnrelatedNewFileIncreasingCoverageDebt(t *testing.T) {
	before := makeFreshRouteCatalogTree(t, `package engine

type ReplicaRouter struct{}

func (r *ReplicaRouter) Select() int {
	return 1
}
`)
	post := cloneTreeBlobs(before)
	post["internal/gateway/gateway_endpoint.go"] = `package gateway

func ping() int {
	return routeBudgetProbe()
}
`
	post["internal/gateway/new_concept.go"] = `package gateway

func routeBudgetProbe() int {
	return 1
}
`
	witnesses, ok := runHelperSplitVerify(t, before, post)
	if ok {
		t.Fatalf("expected unrelated new file increasing coverage_debt to be rejected, got post=%+v", witnesses.PostApply)
	}
}

func TestVerifyWithinDeadlineRejectsHelperSplitPlusSeparateUncoveredConcept(t *testing.T) {
	before := makeFreshRouteCatalogTree(t, `package engine

type ReplicaRouter struct{}

type routeSlotState struct{ score int }

func (r *ReplicaRouter) Select() int {
	return scoreRouteSlot(routeSlotState{score: 1})
}

func scoreRouteSlot(s routeSlotState) int {
	return s.score
}
`)
	post := cloneTreeBlobs(before)
	post["internal/engine/replica_router.go"] = `package engine

type ReplicaRouter struct{}

func (r *ReplicaRouter) Select() int {
	return scoreRouteSlot(routeSlotState{score: 1})
}
`
	post["internal/engine/replica_router_helpers.go"] = `package engine

type routeSlotState struct{ score int }

func scoreRouteSlot(s routeSlotState) int {
	return s.score
}
`
	post["internal/gateway/gateway_endpoint.go"] = `package gateway

func ping() int {
	return routeBudgetProbe()
}
`
	post["internal/gateway/extra.go"] = `package gateway

func routeBudgetProbe() int {
	return 1
}
`
	witnesses, ok := runHelperSplitVerify(t, before, post)
	if ok {
		t.Fatalf("expected helper split plus separate uncovered concept to be rejected, got post=%+v", witnesses.PostApply)
	}
}
