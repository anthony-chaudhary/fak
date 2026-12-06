package tokenizer

import (
	"runtime"
	"sync"
	"unicode/utf8"
)

const (
	parallelEncodeMinBytes   = 16 << 10
	parallelEncodeMinChunk   = 8 << 10
	parallelEncodeMaxWorkers = 8
	parallelEncodeMinPieces  = 256
)

type parallelUnit struct {
	text     string
	addedID  int
	hasAdded bool
}

func parallelWorkers(totalBytes int) int {
	if totalBytes <= parallelEncodeMinBytes {
		return 1
	}
	procs := runtime.GOMAXPROCS(0)
	if procs <= 1 {
		return 1
	}
	w := totalBytes / parallelEncodeMinChunk
	if w > procs {
		w = procs
	}
	if w > parallelEncodeMaxWorkers {
		w = parallelEncodeMaxWorkers
	}
	if w < 2 {
		return 1
	}
	return w
}

func (t *Tokenizer) canSplitNewlineBoundary() bool {
	if t.metaspace || t.prefixSpace || t.hfByteLevel == hfByteLevelWhole {
		return false
	}
	if t.hfByteLevel == hfByteLevelRegex || t.split == nil {
		return true
	}
	if t.customSplit {
		return false
	}
	switch t.preTokKind {
	case preTokByteLevel, preTokQwen, preTokGLM4, preTokDeepSeek3, preTokO200k:
		return true
	default:
		return false
	}
}

func isSafeNewlineSplit(s string, pos int) bool {
	if pos <= 0 || pos >= len(s) || s[pos-1] != '\n' {
		return false
	}
	b := s[pos]
	return b < utf8.RuneSelf && asciiClass[b]&(asciiLetter|asciiDigit) != 0
}

func findSafeNewlineSplit(s string, target, minPos, maxPos int) int {
	if target <= minPos {
		target = minPos + 1
	}
	if target >= maxPos {
		target = maxPos - 1
	}
	if target <= minPos || target >= maxPos {
		return -1
	}
	maxDist := max(target-minPos, maxPos-target)
	for d := 0; d <= maxDist; d++ {
		if r := target + d; r < maxPos && isSafeNewlineSplit(s, r) {
			return r
		}
		if d > 0 {
			if l := target - d; l > minPos && isSafeNewlineSplit(s, l) {
				return l
			}
		}
	}
	return -1
}

func splitNewlineChunks(s string, maxChunks int) []string {
	if maxChunks < 2 || len(s) <= parallelEncodeMinChunk {
		return nil
	}
	chunks := make([]string, 0, maxChunks)
	prev := 0
	for k := 1; k < maxChunks; k++ {
		target := (len(s) * k) / maxChunks
		limit := len(s) - 1
		if k+1 < maxChunks {
			nextTarget := (len(s) * (k + 1)) / maxChunks
			if nextTarget > target && nextTarget < limit {
				limit = nextTarget
			}
		}
		pos := findSafeNewlineSplit(s, target, prev, limit)
		if pos <= prev {
			continue
		}
		chunks = append(chunks, s[prev:pos])
		prev = pos
	}
	if len(chunks) == 0 {
		return nil
	}
	if prev < len(s) {
		chunks = append(chunks, s[prev:])
	}
	return chunks
}

func (t *Tokenizer) encodeParallel(text string) ([]int, error) {
	w := parallelWorkers(len(text))
	if w < 2 {
		return nil, nil
	}
	end := len(text)
	units := make([]parallelUnit, 0, 16)
	for run, search := 0, 0; run < end || search < end; {
		match, found := t.nextAddedMatch(text, run, search, end)
		chunk := text[run:end]
		if found {
			chunk = text[run:match.start]
		}
		if found {
			units = append(units, parallelUnit{text: chunk, addedID: match.id, hasAdded: true})
			run, search = match.end, match.next
		} else {
			if chunk != "" {
				units = append(units, parallelUnit{text: chunk})
			}
			break
		}
	}
	if len(units) == 0 {
		return nil, nil
	}
	if len(units) == 1 && !units[0].hasAdded {
		return t.appendOrdinaryParallel(nil, units[0].text, nil)
	}

	canSplit := t.canSplitNewlineBoundary()
	if canSplit {
		expanded := make([]parallelUnit, 0, len(units))
		for _, u := range units {
			if len(u.text) > parallelEncodeMinChunk {
				subW := len(u.text) / parallelEncodeMinChunk
				if subW > w {
					subW = w
				}
				if sub := splitNewlineChunks(u.text, subW); len(sub) >= 2 {
					for i, s := range sub {
						eu := parallelUnit{text: s}
						if i == len(sub)-1 && u.hasAdded {
							eu.addedID = u.addedID
							eu.hasAdded = true
						}
						expanded = append(expanded, eu)
					}
					continue
				}
			}
			expanded = append(expanded, u)
		}
		units = expanded
	}

	if len(units) < 2 {
		ids := make([]int, 0, len(text)/3+8)
		var err error
		for _, u := range units {
			if u.text != "" {
				ids, err = t.appendOrdinarySerial(ids, u.text, nil)
				if err != nil {
					return nil, err
				}
			}
			if u.hasAdded {
				ids = append(ids, u.addedID)
			}
		}
		return ids, nil
	}

	if w > len(units) {
		w = len(units)
	}

	type unitRange struct{ lo, hi, bytes int }
	ranges := make([]unitRange, 0, w)
	targetPerWorker := max(1, len(text)/w)
	lo := 0
	for len(ranges) < w-1 && lo < len(units) {
		bytes := 0
		hi := lo
		for hi < len(units) && (bytes < targetPerWorker || hi == lo) {
			bytes += len(units[hi].text)
			hi++
			if len(units)-hi <= (w - 1 - len(ranges)) {
				break
			}
		}
		ranges = append(ranges, unitRange{lo: lo, hi: hi, bytes: bytes})
		lo = hi
	}
	if lo < len(units) {
		bytes := 0
		for i := lo; i < len(units); i++ {
			bytes += len(units[i].text)
		}
		ranges = append(ranges, unitRange{lo: lo, hi: len(units), bytes: bytes})
	}

	engine := t.getBPEEngine()
	results := make([][]int, len(ranges))
	errs := make([]error, len(ranges))

	runRange := func(idx int, r unitRange) {
		sc := engine.getScratch()
		defer engine.putScratch(sc)
		local := make([]int, 0, r.bytes/2+16)
		for i := r.lo; i < r.hi; i++ {
			u := units[i]
			if u.text != "" {
				var err error
				local, err = t.appendOrdinarySerialScratch(engine, sc, local, u.text, nil)
				if err != nil {
					errs[idx] = err
					return
				}
			}
			if u.hasAdded {
				local = append(local, u.addedID)
			}
		}
		results[idx] = local
	}

	var wg sync.WaitGroup
	for i := 1; i < len(ranges); i++ {
		wg.Add(1)
		go func(idx int, r unitRange) {
			defer wg.Done()
			runRange(idx, r)
		}(i, ranges[i])
	}
	runRange(0, ranges[0])
	wg.Wait()

	total := 0
	for i, err := range errs {
		if err != nil {
			return nil, err
		}
		total += len(results[i])
	}
	out := make([]int, total)
	off := 0
	for _, r := range results {
		off += copy(out[off:], r)
	}
	return out, nil
}

func (t *Tokenizer) appendOrdinaryParallel(ids []int, chunk string, addedCheck func(int) bool) ([]int, error) {
	w := parallelWorkers(len(chunk))
	if w < 2 {
		return t.appendOrdinarySerial(ids, chunk, addedCheck)
	}
	engine := t.getBPEEngine()

	if t.canSplitNewlineBoundary() {
		if subChunks := splitNewlineChunks(chunk, w); len(subChunks) >= 2 {
			results := make([][]int, len(subChunks))
			errs := make([]error, len(subChunks))
			runChunk := func(idx int, sub string) {
				sc := engine.getScratch()
				defer engine.putScratch(sc)
				local := make([]int, 0, len(sub)/2+16)
				var err error
				local, err = t.appendOrdinarySerialScratch(engine, sc, local, sub, addedCheck)
				if err != nil {
					errs[idx] = err
					return
				}
				results[idx] = local
			}
			var wg sync.WaitGroup
			for i := 1; i < len(subChunks); i++ {
				wg.Add(1)
				go func(idx int, sub string) {
					defer wg.Done()
					runChunk(idx, sub)
				}(i, subChunks[i])
			}
			runChunk(0, subChunks[0])
			wg.Wait()
			return concatParallelIDs(ids, results, errs)
		}
	}

	pieces := make([]string, 0, len(chunk)/4+16)
	if err := t.forEachOrdinaryPiece(chunk, func(piece string) error {
		pieces = append(pieces, piece)
		return nil
	}); err != nil {
		return nil, err
	}
	if len(pieces) < parallelEncodeMinPieces {
		sc := engine.getScratch()
		defer engine.putScratch(sc)
		for _, p := range pieces {
			var err error
			ids, err = engine.appendByteLevelPieceScratch(t, ids, p, addedCheck, sc)
			if err != nil {
				return nil, err
			}
		}
		return ids, nil
	}

	if w > len(pieces) {
		w = len(pieces)
	}
	results := make([][]int, w)
	errs := make([]error, w)
	runPieces := func(idx, lo, hi int) {
		sc := engine.getScratch()
		defer engine.putScratch(sc)
		local := make([]int, 0, (hi-lo)*2)
		for i := lo; i < hi; i++ {
			var err error
			local, err = engine.appendByteLevelPieceScratch(t, local, pieces[i], addedCheck, sc)
			if err != nil {
				errs[idx] = err
				return
			}
		}
		results[idx] = local
	}
	var wg sync.WaitGroup
	for i := 1; i < w; i++ {
		lo := (len(pieces) * i) / w
		hi := (len(pieces) * (i + 1)) / w
		wg.Add(1)
		go func(idx, lo, hi int) {
			defer wg.Done()
			runPieces(idx, lo, hi)
		}(i, lo, hi)
	}
	runPieces(0, 0, len(pieces)/w)
	wg.Wait()
	return concatParallelIDs(ids, results, errs)
}

func concatParallelIDs(ids []int, results [][]int, errs []error) ([]int, error) {
	total := len(ids)
	for i, err := range errs {
		if err != nil {
			return nil, err
		}
		total += len(results[i])
	}
	if cap(ids) < total {
		grown := make([]int, len(ids), total)
		copy(grown, ids)
		ids = grown
	}
	for _, r := range results {
		ids = append(ids, r...)
	}
	return ids, nil
}
