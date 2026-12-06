package agent

import (
	"context"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"sort"
	"time"

	"github.com/anthony-chaudhary/fak/internal/l3kv"
	"github.com/anthony-chaudhary/fak/internal/model"
	"github.com/anthony-chaudhary/fak/internal/radixkv"
)

// PriorSessionReloadOptions bounds startup reload of persisted warm-disk sessions.
type PriorSessionReloadOptions struct {
	MaxEntries  int
	MaxBytes    int64
	ScopeFilter *radixkv.CacheIdentity
}

// PriorSessionReloadEntry records the outcome of one persisted session candidate.
type PriorSessionReloadEntry struct {
	IdentityDir  string
	Key          string
	Scope        radixkv.CacheIdentity
	SpecIdentity string
	Tokens       int
	ReadBytes    int64
	Outcome      string
	Reason       string
}

// PriorSessionReloadReport summarizes a RestorePriorSessions pass.
type PriorSessionReloadReport struct {
	Scanned        int
	Restored       int
	Skipped        int
	Faulted        int
	RestoredTokens int
	ReadBytes      int64
	Duration       time.Duration
	Entries        []PriorSessionReloadEntry
}

type priorSessionCandidate struct {
	subdir       string
	identityUsed uint64
	entry        learnedIndexEntry
}

// RestorePriorSessions reloads persisted warm-disk prefix snapshots into the live tree.
func (p *InKernelPlanner) RestorePriorSessions(ctx context.Context, opts PriorSessionReloadOptions) (PriorSessionReloadReport, error) {
	start := time.Now()
	var report PriorSessionReloadReport
	defer func() {
		report.Duration = time.Since(start)
	}()

	if ctx == nil {
		ctx = context.Background()
	}
	if p == nil || p.m == nil || p.tree == nil {
		return report, nil
	}

	cfg, identity := p.warmDiskState()
	if cfg.Disabled || identity == "" {
		return report, nil
	}
	resolved, err := resolveWarmDiskConfig(cfg)
	if err != nil || resolved.Disabled {
		return report, nil
	}
	info, err := os.Stat(resolved.Dir)
	if err != nil || !info.IsDir() {
		return report, nil
	}

	maxEntries := opts.MaxEntries
	if maxEntries <= 0 {
		maxEntries = defaultWarmDiskEntries
	}

	candidates, indices, ok := collectPriorSessionCandidates(resolved.Dir)
	if !ok {
		return report, nil
	}

	execution := p.warmDiskExecutionIdentity()
	stores := make(map[string]*learnedPrefixStore)
	var legacyStore *l3kv.DiskStore

	for _, cand := range candidates {
		if report.Restored >= maxEntries {
			break
		}
		if opts.MaxBytes > 0 && report.ReadBytes >= opts.MaxBytes {
			break
		}
		if err := ctx.Err(); err != nil {
			report.Duration = time.Since(start)
			return report, err
		}
		report.Scanned++
		rec := p.restorePriorSessionCandidate(ctx, resolved, identity, execution, opts, cand, stores, &legacyStore, indices, &report)
		report.Entries = append(report.Entries, rec)
	}

	return report, nil
}

func collectPriorSessionCandidates(dir string) ([]priorSessionCandidate, map[string]learnedIndex, bool) {
	dirEntries, err := os.ReadDir(dir)
	if err != nil {
		return nil, nil, false
	}
	var candidates []priorSessionCandidate
	indices := make(map[string]learnedIndex)
	for _, de := range dirEntries {
		if !de.IsDir() || de.Name() == warmDiskSlotsDir {
			continue
		}
		subdir := de.Name()
		idx, ok, valid := loadLearnedIndex(filepath.Join(dir, subdir, learnedIndexFile))
		if !ok || !valid {
			continue
		}
		indices[subdir] = idx
		identityUsed, _ := readWordFile(filepath.Join(dir, subdir, learnedUsedFile))
		for _, st := range idx.States {
			candidates = append(candidates, priorSessionCandidate{subdir: subdir, identityUsed: identityUsed, entry: st})
		}
	}
	sort.Slice(candidates, func(i, j int) bool {
		if candidates[i].identityUsed != candidates[j].identityUsed {
			return candidates[i].identityUsed > candidates[j].identityUsed
		}
		if candidates[i].entry.Used != candidates[j].entry.Used {
			return candidates[i].entry.Used > candidates[j].entry.Used
		}
		if candidates[i].entry.Key != candidates[j].entry.Key {
			return candidates[i].entry.Key < candidates[j].entry.Key
		}
		return candidates[i].subdir < candidates[j].subdir
	})
	return candidates, indices, true
}

func (p *InKernelPlanner) restorePriorSessionCandidate(
	ctx context.Context,
	resolved WarmDiskConfig,
	identity, execution string,
	opts PriorSessionReloadOptions,
	cand priorSessionCandidate,
	stores map[string]*learnedPrefixStore,
	legacyStore **l3kv.DiskStore,
	indices map[string]learnedIndex,
	report *PriorSessionReloadReport,
) PriorSessionReloadEntry {
	rec := PriorSessionReloadEntry{
		IdentityDir: cand.subdir,
		Key:         cand.entry.Key,
	}
	store, err := openPriorSessionStore(resolved, cand.subdir, stores, legacyStore, indices)
	if err != nil {
		rec.Outcome, rec.Reason = "fault", "store_open_failed"
		report.Faulted++
		return rec
	}
	payload, found, err := store.lookupRecord(ctx, cand.entry.Key, resolved.MaxRecordBytes)
	if err != nil {
		rec.Outcome, rec.Reason = "fault", "read_failed"
		report.Faulted++
		return rec
	}
	if !found {
		rec.Outcome, rec.Reason = "skipped", "absent"
		report.Skipped++
		return rec
	}
	rec.ReadBytes = int64(len(payload))
	report.ReadBytes += rec.ReadBytes

	var envelope warmDiskEnvelope
	if json.Unmarshal(payload, &envelope) != nil {
		rec.Outcome, rec.Reason = "fault", "envelope_invalid"
		report.Faulted++
		return rec
	}
	rec.Scope = envelope.Spec.Scope
	rec.SpecIdentity = envelope.Spec.Identity
	rec.Tokens = len(envelope.Tokens)

	if reason, skip := p.validatePriorSessionEnvelope(envelope, identity, execution, opts); skip {
		rec.Outcome, rec.Reason = "skipped", reason
		report.Skipped++
		return rec
	} else if reason != "" {
		rec.Outcome, rec.Reason = "fault", reason
		report.Faulted++
		return rec
	}

	snap, err := p.decodeWarmDiskSnapshot(envelope)
	if err != nil {
		rec.Outcome, rec.Reason = "fault", "snapshot_decode_failed"
		report.Faulted++
		return rec
	}
	snap.ExecutionPolicy = envelope.ExecutionPolicy
	snap.DenseGPULayers = envelope.DenseGPULayers
	snap.GPULayers = envelope.GPULayers
	if snap.Tokens != len(envelope.Tokens) || snap.Tokens <= 0 {
		snap.Close()
		rec.Outcome, rec.Reason = "fault", "snapshot_token_mismatch"
		report.Faulted++
		return rec
	}
	if err := p.admitWarmDiskSnapshot(envelope.Spec.Scope, envelope.Tokens, snap, envelope.Logits); err != nil {
		snap.Close()
		rec.Outcome, rec.Reason = "fault", "snapshot_admission_failed"
		report.Faulted++
		return rec
	}
	_ = store.touch(cand.entry.Key)
	rec.Outcome = "restored"
	report.Restored++
	report.RestoredTokens += len(envelope.Tokens)
	return rec
}

func openPriorSessionStore(resolved WarmDiskConfig, subdir string, stores map[string]*learnedPrefixStore, legacyStore **l3kv.DiskStore, indices map[string]learnedIndex) (*learnedPrefixStore, error) {
	if store := stores[subdir]; store != nil {
		return store, nil
	}
	if *legacyStore == nil {
		ls, err := l3kv.NewDiskStore(resolved.Dir)
		if err != nil {
			return nil, err
		}
		*legacyStore = ls
	}
	subStore, err := l3kv.NewDiskStore(filepath.Join(resolved.Dir, subdir))
	if err != nil {
		return nil, err
	}
	idx := indices[subdir]
	var maxTick int64
	for _, st := range idx.States {
		if st.Used > maxTick {
			maxTick = st.Used
		}
	}
	store := &learnedPrefixStore{
		cfg:      resolved,
		root:     resolved.Dir,
		identity: subdir,
		store:    subStore,
		legacy:   *legacyStore,
		index:    idx,
		tick:     maxTick,
	}
	stores[subdir] = store
	return store, nil
}

func (p *InKernelPlanner) validatePriorSessionEnvelope(envelope warmDiskEnvelope, identity, execution string, opts PriorSessionReloadOptions) (string, bool) {
	if opts.ScopeFilter != nil && envelope.Spec.Scope != *opts.ScopeFilter {
		return "scope_filtered", true
	}
	if envelope.Version != warmDiskEnvelopeVersion {
		return "version_mismatch", true
	}
	if envelope.ModelIdentity != identity {
		return "model_identity_changed", true
	}
	if envelope.Execution != execution {
		return "execution_mismatch", true
	}
	if len(envelope.Logits) != p.m.Cfg.VocabSize {
		return "logits_shape_mismatch", false
	}
	if envelope.ExecutionPolicy > model.ExecutionPolicyDeviceOnly || envelope.DenseGPULayers < 0 || envelope.GPULayers < 0 ||
		envelope.DenseGPULayers > p.m.Cfg.NumLayers || envelope.GPULayers > p.m.Cfg.NumLayers {
		return "snapshot_policy_invalid", false
	}
	return "", false
}

func (p *InKernelPlanner) decodeWarmDiskSnapshot(envelope warmDiskEnvelope) (*model.PrefixSnapshot, error) {
	switch envelope.Codec {
	case "cpu-v1":
		return model.DecodeCPUPrefixSnapshot(envelope.Snapshot, p.m.Cfg)
	case "host-v1":
		host, err := model.DecodeHostPrefixSnapshot(envelope.Snapshot, p.backend, p.m.Cfg)
		if err != nil {
			return nil, err
		}
		snap, err := host.Restore()
		host.Close()
		return snap, err
	default:
		return nil, errors.New("unknown snapshot codec")
	}
}
