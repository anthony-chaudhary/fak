package vdso

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"strconv"
	"strings"
	"sync/atomic"

	"github.com/anthony-chaudhary/fak/internal/abi"
)

type ResultReplicationStatus string

const (
	ResultResidentOnly        ResultReplicationStatus = "resident_only"
	ResultFullyReplicated     ResultReplicationStatus = "fully_replicated"
	ResultPartiallyReplicated ResultReplicationStatus = "partially_replicated"
)

const MetaResultReplication = "result_replication"

const (
	MetaToolchainDependent = "toolchain_dependent"
	MetaBinaryIdentity     = "binary_identity"
	MetaToolchainIdentity  = "toolchain_identity"
)

type ResultStore interface {
	Store(context.Context, abi.Ref) error
}

type ResultStoreReceipt struct {
	Ref                 abi.Ref
	Resident            bool
	Durable             bool
	Replication         ResultReplicationStatus
	ProducerDiagnostics string
}

type PartialReplicationError struct {
	Receipt ResultStoreReceipt
	Cause   error
}

func (e *PartialReplicationError) Error() string {
	if e == nil || e.Cause == nil {
		return "vdso: partial result-store replication"
	}
	return "vdso: partial result-store replication: " + e.Cause.Error()
}

func (e *PartialReplicationError) Unwrap() error {
	if e == nil {
		return nil
	}
	return e.Cause
}

func (v *VDSO) StoreResult(ctx context.Context, c *abi.ToolCall, r *abi.Result) (ResultStoreReceipt, error) {
	return v.storeResult(ctx, c, r, 0)
}

func (v *VDSO) storeResult(ctx context.Context, c *abi.ToolCall, r *abi.Result, historicalEngineNS int64) (ResultStoreReceipt, error) {
	if c == nil || r == nil || r.Status != abi.StatusOK || destructive(c) {
		return ResultStoreReceipt{}, nil
	}
	if isStateDriftOrMutation(c, r) {
		v.InvalidatePromoted(c.Tool)
		return ResultStoreReceipt{}, nil
	}
	readOnly := v.isReadOnly(c)
	if !readOnly && HasIdempotencyReceipt(r.Meta) {
		v.PromoteReadOnly(c.Tool)
		readOnly = true
	}
	if !readOnly {
		return ResultStoreReceipt{}, nil
	}
	if !toolCacheIdentityKnown(c) {
		return ResultStoreReceipt{}, nil
	}
	if r.Meta != nil && r.Meta["served_by"] == "vdso" {
		return ResultStoreReceipt{}, nil
	}
	args := v.bytes(ctx, c.Args)
	if v.resourceMisnamed(c, args) {
		return ResultStoreReceipt{}, nil
	}
	if v.NearDupOf() && negativeResult(v.bytes(ctx, r.Payload)) {
		return ResultStoreReceipt{}, nil
	}
	wit := v.resolveWitness(c, r)
	if v.searchCache != nil && (IsSearchTool(c.Tool) || ExtractToolPattern(args) != "") {
		if v.searchCache.Put(c, args, r, wit) {
			atomic.AddInt64(&v.fills, 1)
		}
		producerDiagnostics, err := canonicalProducerDiagnostics(metaValue(r.Meta, MetaProducerDiagnostics))
		if err != nil {
			return ResultStoreReceipt{}, err
		}
		v.regMu.RLock()
		durable := v.resultStore
		v.regMu.RUnlock()
		if durable != nil {
			receipt, err := writeThroughResult(ctx, r.Payload, func(_ context.Context, ref abi.Ref) (bool, error) {
				return true, nil
			}, durable)
			receipt.Resident = true
			receipt.ProducerDiagnostics = producerDiagnostics
			return receipt, err
		}
		return ResultStoreReceipt{
			Ref:                 r.Payload,
			Resident:            true,
			Replication:         ResultResidentOnly,
			ProducerDiagnostics: producerDiagnostics,
		}, nil
	}
	producerDiagnostics, err := canonicalProducerDiagnostics(metaValue(r.Meta, MetaProducerDiagnostics))
	if err != nil {
		return ResultStoreReceipt{}, err
	}

	v.regMu.RLock()
	durable := v.resultStore
	v.regMu.RUnlock()

	var key string
	receipt, err := writeThroughResult(ctx, r.Payload, func(_ context.Context, ref abi.Ref) (bool, error) {
		var stored bool
		key, stored = v.storeResidentResultWithTiming(c, args, ref, wit, producerDiagnostics, historicalEngineNS)
		return stored, nil
	}, durable)
	receipt.ProducerDiagnostics = producerDiagnostics
	if !receipt.Resident {
		if status, ok := v.resultReplication(key, r.Payload); ok {
			receipt.Resident = true
			receipt.Durable = status == ResultFullyReplicated
			receipt.Replication = status
		}
		return receipt, err
	}
	if receipt.Replication != ResultResidentOnly {
		v.setResultReplication(key, r.Payload, receipt.Replication)
	}
	return receipt, err
}

func (v *VDSO) RestoreResult(ctx context.Context, c *abi.ToolCall, receipt ResultStoreReceipt) error {
	if c == nil || !receipt.Resident || !toolCacheIdentityKnown(c) {
		return nil
	}
	diagnostics, err := canonicalProducerDiagnostics(receipt.ProducerDiagnostics)
	if err != nil {
		return err
	}
	args := v.bytes(ctx, c.Args)
	_, stored := v.storeResidentResult(c, args, receipt.Ref, v.resolveWitness(c, nil), diagnostics)
	if stored && receipt.Replication != "" {
		v.setResultReplication(v.keyFor(c, args), receipt.Ref, receipt.Replication)
	}
	return nil
}

func toolCacheIdentityKnown(c *abi.ToolCall) bool {
	if !metaTrue(c, MetaToolchainDependent) {
		return true
	}
	return metaValue(c.Meta, MetaBinaryIdentity) != "" && metaValue(c.Meta, MetaToolchainIdentity) != ""
}

func toolCacheIdentityHash(c *abi.ToolCall, base string) string {
	if !metaTrue(c, MetaToolchainDependent) {
		return base
	}
	var framed strings.Builder
	for _, part := range []string{metaValue(c.Meta, MetaBinaryIdentity), metaValue(c.Meta, MetaToolchainIdentity), base} {
		framed.WriteString(strconv.Itoa(len(part)))
		framed.WriteByte(':')
		framed.WriteString(part)
	}
	sum := sha256.Sum256([]byte(framed.String()))
	return hex.EncodeToString(sum[:])[:24]
}

func metaValue(meta map[string]string, key string) string {
	if meta == nil {
		return ""
	}
	return meta[key]
}

func (v *VDSO) keyFor(c *abi.ToolCall, args []byte) string {
	v.mu.Lock()
	defer v.mu.Unlock()
	return v.keyLocked(c, args)
}

type residentResultStore func(context.Context, abi.Ref) (bool, error)

func writeThroughResult(ctx context.Context, ref abi.Ref, current residentResultStore, durable ResultStore) (ResultStoreReceipt, error) {
	receipt := ResultStoreReceipt{Ref: ref}
	resident, err := current(ctx, ref)
	if err != nil || !resident {
		return receipt, err
	}
	receipt.Resident = true
	receipt.Replication = ResultResidentOnly
	if durable == nil {
		return receipt, nil
	}
	if err := durable.Store(ctx, ref); err != nil {
		receipt.Replication = ResultPartiallyReplicated
		return receipt, &PartialReplicationError{Receipt: receipt, Cause: err}
	}
	receipt.Durable = true
	receipt.Replication = ResultFullyReplicated
	return receipt, nil
}

func (v *VDSO) storeResidentResult(c *abi.ToolCall, args []byte, ref abi.Ref, witness, producerDiagnostics string) (string, bool) {
	return v.storeResidentResultWithTiming(c, args, ref, witness, producerDiagnostics, 0)
}

func (v *VDSO) storeResidentResultWithTiming(c *abi.ToolCall, args []byte, ref abi.Ref, witness, producerDiagnostics string, historicalEngineNS int64) (string, bool) {
	if !toolCacheIdentityKnown(c) {
		return "", false
	}
	var key string
	fillJobs, evictJobs := func() (fill, evicted []emitJob) {
		v.mu.Lock()
		defer v.mu.Unlock()
		key = v.keyLocked(c, args)
		if v.revokedLocked(witness) {
			return nil, nil
		}
		if _, ok := v.cache[key]; ok {
			return nil, nil
		}
		fPath, fMtime, fSize, fHash, isDir, _ := extractFileValidation(c, args)
		e := &entry{
			historicalEngineNS:  historicalEngineNS,
			key:                 key,
			ref:                 ref,
			witness:             witness,
			filledAt:            v.clock(),
			replication:         ResultResidentOnly,
			producerDiagnostics: producerDiagnostics,
			filePath:            fPath,
			fileMtime:           fMtime,
			fileSize:            fSize,
			contentHash:         fHash,
			isDir:               isDir,
		}
		el := v.lru.PushFront(e)
		v.cache[key] = el
		if fPath != "" && witness != "" {
			v.recordFileWitnessLocked(fPath, witness)
		}
		atomic.AddInt64(&v.fills, 1)
		abi.PinResolved(ref)
		fill = []emitJob{{key: key, ref: ref, witness: witness}}
		for v.lru.Len() > v.cap {
			back := v.lru.Back()
			if back == nil {
				break
			}
			ce := back.Value.(*entry)
			v.lru.Remove(back)
			delete(v.cache, ce.key)
			v.untrackFileWitnessLocked(ce.filePath, ce.witness)
			abi.UnpinResolved(ce.ref)
			v.evictions++
			evicted = append(evicted, emitJob{key: ce.key, ref: ce.ref, witness: ce.witness})
		}
		return fill, evicted
	}()
	for _, j := range fillJobs {
		v.emitCache(CacheFill, j.key, j.ref, j.witness)
	}
	for _, j := range evictJobs {
		v.emitCache(CacheEvict, j.key, j.ref, j.witness)
	}
	return key, len(fillJobs) != 0
}

func (v *VDSO) resultReplication(key string, ref abi.Ref) (ResultReplicationStatus, bool) {
	v.mu.Lock()
	defer v.mu.Unlock()
	el, ok := v.cache[key]
	if !ok {
		return "", false
	}
	e := el.Value.(*entry)
	if !sameResultRef(e.ref, ref) {
		return "", false
	}
	return e.replication, true
}

func (v *VDSO) setResultReplication(key string, ref abi.Ref, status ResultReplicationStatus) {
	v.mu.Lock()
	if el, ok := v.cache[key]; ok {
		e := el.Value.(*entry)
		if sameResultRef(e.ref, ref) {
			e.replication = status
		}
	}
	v.mu.Unlock()
}

func sameResultRef(a, b abi.Ref) bool {
	return a.Kind == b.Kind &&
		a.Digest == b.Digest &&
		bytes.Equal(a.Inline, b.Inline) &&
		a.Handle == b.Handle &&
		a.Len == b.Len &&
		a.Taint == b.Taint &&
		a.Scope == b.Scope
}

type emitJob struct {
	key     string
	ref     abi.Ref
	witness string
}
