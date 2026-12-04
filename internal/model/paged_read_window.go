package model

import "slices"

type PagedReadWindow struct {
	OwnedBlockIDs    []int
	ReadBlockIDs     []int
	PayloadBytesRead int64
	UniqueBytesRead  int64
	BytesPerBlock    int64
}

type pagedReadCollector struct {
	seen              map[int]struct{}
	planePrefixValues map[int]int
	readBytes         int64
	uniqueBytes       int64
}

func (c *pagedReadCollector) record(id, values int) {
	c.seen[id] = struct{}{}
	c.readBytes += int64(values) * 4
	if prior := c.planePrefixValues[id]; values > prior {
		c.uniqueBytes += int64(values-prior) * 4
		c.planePrefixValues[id] = values
	}
}

func (s *PagedKV) ToKVCacheWithPageReads(cfg Config) (*KVCache, PagedReadWindow) {
	collector := pagedReadCollector{seen: make(map[int]struct{}, len(s.table)), planePrefixValues: make(map[int]int)}
	cache := s.copyKVRows(cfg, &collector)
	resident := slices.Clone(s.table)
	slices.Sort(resident)
	resident = slices.Compact(resident)
	read := make([]int, 0, len(collector.seen))
	for id := range collector.seen {
		read = append(read, id)
	}
	slices.Sort(read)
	return cache, PagedReadWindow{OwnedBlockIDs: resident, ReadBlockIDs: read, PayloadBytesRead: collector.readBytes, UniqueBytesRead: collector.uniqueBytes, BytesPerBlock: int64(s.pool.blockFloats()) * 4}
}
