package model

import "fmt"

func (t *ExpertCheckpointTier) mappedExpertRaw(name string) ([]byte, expertCheckpointEntry, error) {
	if t == nil {
		return nil, expertCheckpointEntry{}, fmt.Errorf("%w: %s", ErrGGUFExpertNotFound, name)
	}
	t.mu.Lock()
	entry, ok := t.index[name]
	var src *ggufExpertSource
	if ok && entry.shard >= 0 && entry.shard < len(t.shards) {
		src = t.shards[entry.shard]
	}
	t.mu.Unlock()
	if src == nil {
		return nil, entry, fmt.Errorf("%w: %s", ErrGGUFExpertNotFound, name)
	}
	if data, mapped := src.mappedData(); mapped {
		off, size, ok := src.expertReadSpan(entry.fused, entry.expert)
		if !ok || off < 0 || size <= 0 || size > int64(len(data)) || off > int64(len(data))-size {
			return nil, entry, fmt.Errorf("%w: %s outside its shard mapping", ErrGGUFExpertMetadata, name)
		}
		return data[off : off+size : off+size], entry, nil
	}
	if _, mapped := src.r.(ggufReadOnlyRange); mapped {
		raw, err := src.readExpertReadOnly(entry.fused, entry.expert)
		return raw, entry, err
	}
	return nil, entry, fmt.Errorf("ergo expert-lru: %s streams from an unmapped shard; set FAK_GGUF_MMAP=1 (and the expert page cache) so refills read the file mapping instead of copying routed experts into host memory", name)
}
