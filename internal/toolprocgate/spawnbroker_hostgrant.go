package toolprocgate

import (
	"context"
	"errors"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"github.com/anthony-chaudhary/fak/internal/hostgrant"
)

const (
	EnvSpawnHostGrantID         = "FAK_SPAWN_HOST_GRANT_ID"
	EnvSpawnHostGrantGeneration = "FAK_SPAWN_HOST_GRANT_GENERATION"

	// Typed refusal reasons returned in SpawnAudit.Reason.
	ReasonHostCapacityFull = "HOST_CAPACITY_FULL"
	ReasonHostGrantFenced  = "HOST_GRANT_FENCED"
	ReasonHostGrantCancel  = "HOST_GRANT_CANCELLED"
	ReasonHostGrantError   = "HOST_GRANT_ERROR"

	defaultHostGrantTTL = 10 * time.Minute
)

// HostGrantConfig wires a broker to the shared durable host grant ledger.
type HostGrantConfig struct {
	Store hostgrant.Store
	// Owner is the process identity that holds grants until transferred.
	Owner hostgrant.Owner
	// TTL is the advisory expiry stamped on grants; zero means 10 minutes.
	TTL time.Duration
}

// HostGrantMetadata is the sanitized, redacted view of a charged host grant:
// identity, fencing generation, and aggregate cost only (no owner PID/paths).
type HostGrantMetadata struct {
	ID           string `json:"id"`
	Generation   uint64 `json:"generation"`
	Processes    uint64 `json:"processes"`
	Compilers    uint64 `json:"compilers"`
	Transferable bool   `json:"transferable"`
}

type hostGrantConfig struct {
	cfg  HostGrantConfig
	live map[string]hostgrant.Grant
}

// NewSpawnBrokerWithHostGrant returns a broker that charges classified heavy
// child starts to the shared durable host grant before they are admitted.
func NewSpawnBrokerWithHostGrant(cfg HostGrantConfig) *SpawnBroker {
	if cfg.TTL <= 0 {
		cfg.TTL = defaultHostGrantTTL
	}
	return &SpawnBroker{host: &hostGrantConfig{cfg: cfg, live: map[string]hostgrant.Grant{}}}
}

// heavyCompilers are executables that fan out into compiler/linker work.
var heavyCompilers = map[string]bool{
	"go": true, "cargo": true, "rustc": true, "gcc": true, "g++": true, "cc": true,
	"c++": true, "clang": true, "clang++": true, "make": true, "cmake": true,
	"ninja": true, "msbuild": true, "javac": true, "gradle": true, "mvn": true,
	"tsc": true, "nvcc": true,
}

// classifyHeavyChild conservatively prices a start: nil cost means light.
// Only a recognised build/compile tool is charged; unknown argv is never
// silently treated as heavy.
func classifyHeavyChild(argv []string) (hostgrant.Vector, bool) {
	if len(argv) == 0 {
		return hostgrant.Vector{}, false
	}
	name := strings.ToLower(filepath.Base(strings.ReplaceAll(argv[0], `\`, "/")))
	name = strings.TrimSuffix(name, ".exe")
	if !heavyCompilers[name] {
		return hostgrant.Vector{}, false
	}
	return hostgrant.Vector{Processes: 1, Compilers: 1}, true
}

func hostGrantRequestID(a SpawnAttempt) string {
	return "toolproc_" + shortDigest(struct {
		AgentRunID, ParentRunID, ToolCallID, Backend, ArgvDigest string
	}{a.AgentRunID, a.ParentRunID, a.ToolCallID, a.Backend, digest(a.Argv)})
}

func metadataFor(g hostgrant.Grant) *HostGrantMetadata {
	return &HostGrantMetadata{
		ID: g.ID, Generation: g.Generation,
		Processes: g.Cost.Processes, Compilers: g.Cost.Compilers,
		Transferable: true,
	}
}

// acquireHostGrant charges a heavy child. (nil, nil) means no charge applies.
// Replaying the same attempt reuses the live grant instead of double charging.
func (b *SpawnBroker) acquireHostGrant(ctx context.Context, a SpawnAttempt) (*HostGrantMetadata, error) {
	if b == nil || b.host == nil {
		return nil, nil
	}
	cost, heavy := classifyHeavyChild(a.Argv)
	if !heavy {
		return nil, nil
	}
	if ctx == nil {
		ctx = context.Background()
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	cfg := b.host.cfg
	g, err := cfg.Store.TryAcquire(ctx, hostgrant.Request{
		ID: hostGrantRequestID(a), Owner: cfg.Owner, Cost: cost, TTL: cfg.TTL,
	})
	if err != nil {
		return nil, err
	}
	if err := ctx.Err(); err != nil {
		// Cancelled before launch: never leave the grant charged.
		_ = cfg.Store.Release(context.Background(), g)
		return nil, err
	}
	b.mu.Lock()
	if cur, ok := b.host.live[g.ID]; !ok || cur.Generation <= g.Generation {
		b.host.live[g.ID] = g
	}
	b.mu.Unlock()
	return metadataFor(g), nil
}

func hostGrantReason(err error) string {
	switch {
	case errors.Is(err, hostgrant.ErrFull):
		return ReasonHostCapacityFull
	case errors.Is(err, hostgrant.ErrFenced):
		return ReasonHostGrantFenced
	case errors.Is(err, context.Canceled), errors.Is(err, context.DeadlineExceeded):
		return ReasonHostGrantCancel
	default:
		return ReasonHostGrantError
	}
}

func withHostGrantEnv(in []EnvVar, hg *HostGrantMetadata) []EnvVar {
	out := cloneEnv(in)
	set := func(name, value string) {
		for i := range out {
			if out[i].Name == name {
				out[i].Value = value
				return
			}
		}
		out = append(out, EnvVar{Name: name, Value: value})
	}
	set(EnvSpawnHostGrantID, hg.ID)
	set(EnvSpawnHostGrantGeneration, strconv.FormatUint(hg.Generation, 10))
	return out
}

func (b *SpawnBroker) liveHostGrant(meta *HostGrantMetadata) (hostgrant.Grant, error) {
	if b == nil || b.host == nil || meta == nil {
		return hostgrant.Grant{}, hostgrant.ErrFenced
	}
	b.mu.Lock()
	defer b.mu.Unlock()
	g, ok := b.host.live[meta.ID]
	if !ok || g.Generation != meta.Generation {
		return hostgrant.Grant{}, hostgrant.ErrFenced
	}
	return g, nil
}

// TransferHostGrant hands responsibility for a charged grant to the launched
// child (owner), advancing the fencing generation. Stale metadata is fenced.
func (b *SpawnBroker) TransferHostGrant(ctx context.Context, meta *HostGrantMetadata, owner hostgrant.Owner) (*HostGrantMetadata, error) {
	g, err := b.liveHostGrant(meta)
	if err != nil {
		return nil, err
	}
	ng, err := b.host.cfg.Store.Transfer(ctx, g, owner)
	if err != nil {
		return nil, err
	}
	b.mu.Lock()
	b.host.live[ng.ID] = ng
	b.mu.Unlock()
	return metadataFor(ng), nil
}

// ReleaseHostGrant releases exactly the supplied generation.
func (b *SpawnBroker) ReleaseHostGrant(ctx context.Context, meta *HostGrantMetadata) error {
	g, err := b.liveHostGrant(meta)
	if err != nil {
		return err
	}
	if err := b.host.cfg.Store.Release(ctx, g); err != nil {
		return err
	}
	b.mu.Lock()
	delete(b.host.live, g.ID)
	b.mu.Unlock()
	return nil
}
