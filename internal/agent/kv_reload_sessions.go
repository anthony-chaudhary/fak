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

	dirEntries, err := os.ReadDir(resolved.Dir)
	if err != nil {
		return report, nil
	}

	var candidates []priorSessionCandidate
	indices := make(map[string]learnedIndex)
	for _, de := range dirEntries {
		if !de.IsDir() || de.Name() == warmDiskSlotsDir {
			continue
		}
		subdir := de.Name()
		idx, ok, valid := loadLearnedIndex(filepath.Join(resolved.Dir, subdir, learnedIndexFile))
		if !ok || !valid {
			continue
		}
		indices[subdir] = idx
		identityUsed, _ := readWordFile(filepath.Join(resolved.Dir, subdir, learnedUsedFile))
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
		rec := PriorSessionReloadEntry{
			IdentityDir: cand.subdir,
			Key:         cand.entry.Key,
		}

		store := stores[cand.subdir]
		if store == nil {
			if legacyStore == nil {
				legacyStore, err = l3kv.NewDiskStore(resolved.Dir)
				if err != nil {
					rec.Outcome = "fault"
					rec.Reason = "store_open_failed"
					report.Faulted++
					report.Entries = append(report.Entries, rec)
					continue
				}
			}
			subStore, err := l3kv.NewDiskStore(filepath.Join(resolved.Dir, cand.subdir))
			if err != nil {
				rec.Outcome = "fault"
				rec.Reason = "store_open_failed"
				report.Faulted++
				report.Entries = append(report.Entries, rec)
				continue
			}
			idx := indices[cand.subdir]
			var maxTick int64
			for _, st := range idx.States {
				if st.Used > maxTick {
					maxTick = st.Used
				}
			}
			store = &learnedPrefixStore{
				cfg:      resolved,
				root:     resolved.Dir,
				identity: cand.subdir,
				store:    subStore,
				legacy:   legacyStore,
				index:    idx,
				tick:     maxTick,
			}
			stores[cand.subdir] = store
		}

		payload, found, err := store.lookupRecord(ctx, cand.entry.Key, resolved.MaxRecordBytes)
		if err != nil {
			rec.Outcome = "fault"
			rec.Reason = "read_failed"
			report.Faulted++
			report.Entries = append(report.Entries, rec)
			continue
		}
		if !found {
			rec.Outcome = "skipped"
			rec.Reason = "absent"
			report.Skipped++
			report.Entries = append(report.Entries, rec)
			continue
		}
		rec.ReadBytes = int64(len(payload))
		report.ReadBytes += rec.ReadBytes

		var envelope warmDiskEnvelope
		if json.Unmarshal(payload, &envelope) != nil {
			rec.Outcome = "fault"
			rec.Reason = "envelope_invalid"
			report.Faulted++
			report.Entries = append(report.Entries, rec)
			continue
		}

		rec.Scope = envelope.Spec.Scope
		rec.SpecIdentity = envelope.Spec.Identity
		rec.Tokens = len(envelope.Tokens)

		if opts.ScopeFilter != nil && envelope.Spec.Scope != *opts.ScopeFilter {
			rec.Outcome = "skipped"
			rec.Reason = "scope_filtered"
			report.Skipped++
			report.Entries = append(report.Entries, rec)
			continue
		}
		if envelope.Version != warmDiskEnvelopeVersion {
			rec.Outcome = "skipped"
			rec.Reason = "version_mismatch"
			report.Skipped++
			report.Entries = append(report.Entries, rec)
			continue
		}
		if envelope.ModelIdentity != identity {
			rec.Outcome = "skipped"
			rec.Reason = "model_identity_changed"
			report.Skipped++
			report.Entries = append(report.Entries, rec)
			continue
		}
		if envelope.Execution != execution {
			rec.Outcome = "skipped"
			rec.Reason = "execution_mismatch"
			report.Skipped++
			report.Entries = append(report.Entries, rec)
			continue
		}
		if len(envelope.Logits) != p.m.Cfg.VocabSize {
			rec.Outcome = "fault"
			rec.Reason = "logits_shape_mismatch"
			report.Faulted++
			report.Entries = append(report.Entries, rec)
			continue
		}
		if envelope.ExecutionPolicy > model.ExecutionPolicyDeviceOnly || envelope.DenseGPULayers < 0 || envelope.GPULayers < 0 ||
			envelope.DenseGPULayers > p.m.Cfg.NumLayers || envelope.GPULayers > p.m.Cfg.NumLayers {
			rec.Outcome = "fault"
			rec.Reason = "snapshot_policy_invalid"
			report.Faulted++
			report.Entries = append(report.Entries, rec)
			continue
		}

		var snap *model.PrefixSnapshot
		err = nil
		switch envelope.Codec {
		case "cpu-v1":
			snap, err = model.DecodeCPUPrefixSnapshot(envelope.Snapshot, p.m.Cfg)
		case "host-v1":
			var host *model.HostPrefixSnapshot
			host, err = model.DecodeHostPrefixSnapshot(envelope.Snapshot, p.backend, p.m.Cfg)
			if err == nil {
				snap, err = host.Restore()
				host.Close()
			}
		default:
			err = errors.New("unknown snapshot codec")
		}
		if err != nil {
			rec.Outcome = "fault"
			rec.Reason = "snapshot_decode_failed"
			report.Faulted++
			report.Entries = append(report.Entries, rec)
			continue
		}

		snap.ExecutionPolicy = envelope.ExecutionPolicy
		snap.DenseGPULayers = envelope.DenseGPULayers
		snap.GPULayers = envelope.GPULayers
		if snap.Tokens != len(envelope.Tokens) || snap.Tokens <= 0 {
			snap.Close()
			rec.Outcome = "fault"
			rec.Reason = "snapshot_token_mismatch"
			report.Faulted++
			report.Entries = append(report.Entries, rec)
			continue
		}

		if err := p.admitWarmDiskSnapshot(envelope.Spec.Scope, envelope.Tokens, snap, envelope.Logits); err != nil {
			snap.Close()
			rec.Outcome = "fault"
			rec.Reason = "snapshot_admission_failed"
			report.Faulted++
			report.Entries = append(report.Entries, rec)
			continue
		}

		_ = store.touch(cand.entry.Key)
		rec.Outcome = "restored"
		report.Restored++
		report.RestoredTokens += len(envelope.Tokens)
		report.Entries = append(report.Entries, rec)
	}

	return report, nil
}
