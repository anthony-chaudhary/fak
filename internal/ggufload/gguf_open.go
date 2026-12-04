package ggufload

import (
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
)

// Open parses just the GGUF header/metadata at path and returns the parsed File,
// closing the underlying file before returning (it does not retain a tensor reader).
func Open(path string) (*File, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	return Read(f)
}

// OpenWeights opens a GGUF checkpoint for weight reads, transparently assembling a
// merged WeightSource across every shard of a split checkpoint. It identifies the
// config-carrying shard by general.architecture (not the split.no index, whose base
// differs between HuggingFace and llama.cpp), so a caller may hand it any shard path.
func OpenWeights(path string) (*WeightSource, error) {
	return openWeights(path, ggufMmapResolved())
}

// OpenWeightsMapped is OpenWeights with the retained shard readers forced onto a read-only
// memory map, independent of the process-wide FAK_GGUF_MMAP opt-in. It is the llama.cpp
// load shape (llama-mmap.cpp): tensor payloads stay file-backed page-cache pages that the
// kernel can share with another mapper of the same file and reclaim under pressure, instead
// of anonymous Go-heap copies. Platforms without an mmap impl (native Windows) degrade to the
// historical os.Open + ReadAt reader, byte-identically.
func OpenWeightsMapped(path string) (*WeightSource, error) {
	return openWeights(path, true)
}

func openWeights(path string, mmap bool) (*WeightSource, error) {
	ws, err := openBackboneWeights(path, mmap)
	if err != nil {
		return nil, err
	}
	if err := attachDeepSeek41EngramCompanion(ws, path, mmap); err != nil {
		return nil, errors.Join(err, ws.Close())
	}
	return ws, nil
}

func openBackboneWeights(path string, mmap bool) (*WeightSource, error) {
	f, gg, size, err := openAndRead(path)
	if err != nil {
		return nil, err
	}

	splitCount, hasSplit := gg.Uint64("split.count")
	if !hasSplit || splitCount <= 1 {
		// Single-file checkpoint. The retained reader comes from retainShardReader:
		// the parse-only file itself by default, or a read-only mmap of the file
		// under FAK_GGUF_MMAP (gguf_mmap.go) — byte-identical either way.
		r, size, closer, data, err := retainShardReader(path, f, size, mmap)
		if err != nil {
			return nil, err
		}
		ws, err := NewWeightSource(gg, r, size)
		if err != nil {
			_ = closer.Close()
			return nil, err
		}
		ws.data = data
		ws.closers = []io.Closer{closer}
		return ws, nil
	}

	// Split checkpoint: shard 1 carries the model config (general.architecture
	// and friends); later shards carry only split.* metadata plus their tensor
	// subset. The config-carrying shard is identified by general.architecture
	// presence — NOT by split.no, which is 0-indexed in HuggingFace's split
	// writer and 1-indexed in llama.cpp's. If the caller handed us a later shard
	// (no architecture), close it and rebuild from shard 1's path.
	if _, hasArch := gg.String("general.architecture"); !hasArch {
		_ = f.Close()
		shard1, err := firstShardPath(path)
		if err != nil {
			return nil, fmt.Errorf("gguf: %s is a split shard but its name is not a shard path: %w", filepath.Base(path), err)
		}
		return openWeightsSplit(shard1, int(splitCount), mmap)
	}
	return openWeightsSplitFromFirst(path, int(splitCount), f, gg, size, mmap)
}

// openAndRead opens a GGUF file, parses its header, and returns the still-open
// file, the parsed File, and the file size. The caller owns the returned file
// and must Close it.
func openAndRead(path string) (*os.File, *File, int64, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, nil, 0, err
	}
	st, err := f.Stat()
	if err != nil {
		_ = f.Close()
		return nil, nil, 0, err
	}
	gg, err := ReadSize(f, st.Size())
	if err != nil {
		_ = f.Close()
		return nil, nil, 0, err
	}
	return f, gg, st.Size(), nil
}

// shardSuffixRe matches the "-NNNNN-of-MMMMM.gguf" shard suffix that the
// HuggingFace GGUF split writer produces (zero-padded to a fixed width). The
// two capture groups are the shard number and the total count, used to derive
// sibling shard paths while preserving the original padding width.
var shardSuffixRe = regexp.MustCompile(`-(\d+)-of-(\d+)\.gguf$`)

// firstShardPath rewrites a shard path's -N-of-M.gguf suffix to -1-of-M.gguf so
// the caller can open the config-carrying first shard.
func firstShardPath(path string) (string, error) {
	loc := shardSuffixRe.FindStringSubmatchIndex(path)
	if loc == nil {
		return "", fmt.Errorf("no -N-of-M.gguf shard suffix in %q", path)
	}
	// Rebuild the suffix with shard number 1, preserving the original width.
	numStr := path[loc[2]:loc[3]]
	countStr := path[loc[4]:loc[5]]
	width := len(numStr)
	prefix := path[:loc[2]]
	return fmt.Sprintf("%s%0*d-of-%s.gguf", prefix, width, 1, countStr), nil
}

// shardPathCount returns the total shard count encoded in a shard path's
// "-N-of-M.gguf" suffix. ok is false when the path is not a shard path.
func shardPathCount(path string) (count int, ok bool) {
	loc := shardSuffixRe.FindStringSubmatchIndex(path)
	if loc == nil {
		return 0, false
	}
	n, err := strconv.Atoi(path[loc[4]:loc[5]])
	if err != nil || n <= 0 {
		return 0, false
	}
	return n, true
}

// shardPaths expands shard 1's path into the full ordered shard-1..shard-N list,
// preserving the zero-padding width and total count encoded in the filename.
func shardPaths(shard1Path string, count int) ([]string, error) {
	loc := shardSuffixRe.FindStringSubmatchIndex(shard1Path)
	if loc == nil {
		return nil, fmt.Errorf("no -N-of-M.gguf shard suffix in %q", shard1Path)
	}
	numStr := shard1Path[loc[2]:loc[3]]
	countStr := shard1Path[loc[4]:loc[5]]
	width := len(numStr)
	prefix := shard1Path[:loc[2]]
	paths := make([]string, count)
	for i := 0; i < count; i++ {
		paths[i] = fmt.Sprintf("%s%0*d-of-%s.gguf", prefix, width, i+1, countStr)
	}
	return paths, nil
}

// openWeightsSplit opens shard 1 fresh and assembles the merged WeightSource.
func openWeightsSplit(shard1Path string, count int, mmap bool) (*WeightSource, error) {
	f, gg, size, err := openAndRead(shard1Path)
	if err != nil {
		return nil, err
	}
	// The config carrier is identified by general.architecture, not split.no
	// (whose index base differs between HuggingFace and llama.cpp writers).
	if _, ok := gg.String("general.architecture"); !ok {
		_ = f.Close()
		return nil, fmt.Errorf("gguf: %s expected to be the config-carrying shard 1, but general.architecture is absent", shard1Path)
	}
	return openWeightsSplitFromFirst(shard1Path, count, f, gg, size, mmap)
}

// validShardNo reports whether declared split.no is consistent with shard i
// (1-indexed by filename) under either convention: HuggingFace writes a 0-indexed
// split.no (so shard i => i-1) and llama.cpp writes a 1-indexed one (shard i => i).
// An absent split.no is treated as consistent (older/unknown writers).
func validShardNo(declared uint64, present bool, i int) bool {
	if !present {
		return true
	}
	return int(declared) == i-1 || int(declared) == i
}

// openWeightsSplitFromFirst assembles the merged WeightSource given an
// already-open shard 1. It opens shards 2..N, merges their tensor directories,
// and records which shard reader serves each tensor. Each shard's retained
// reader comes from retainShardReader: the parsed file itself by default, or a
// read-only mmap of the shard under FAK_GGUF_MMAP (gguf_mmap.go).
func openWeightsSplitFromFirst(shard1Path string, count int, shard1File *os.File, shard1GG *File, shard1Size int64, mmap bool) (*WeightSource, error) {
	// The declared split.count -- read from the config-carrying shard -- must
	// agree with the -of-M total encoded in the filename. A disagreement means
	// the shard set is not the set this filename claims; refuse before opening
	// any shard rather than assemble a partial model that looks whole.
	if declared, ok := shard1GG.Uint64("split.count"); !ok {
		_ = shard1File.Close()
		return nil, fmt.Errorf("gguf: %s is a split shard but declares no split.count", shard1Path)
	} else if int(declared) != count {
		_ = shard1File.Close()
		return nil, fmt.Errorf("gguf: %s declares split.count=%d, but its filename names a %d-shard set", shard1Path, declared, count)
	}
	if named, ok := shardPathCount(shard1Path); !ok || named != count {
		_ = shard1File.Close()
		return nil, fmt.Errorf("gguf: %s names a %d-shard set in its filename, but the config shard declares split.count=%d", shard1Path, named, count)
	}
	shard1R, shard1Size, shard1Closer, shard1Data, err := retainShardReader(shard1Path, shard1File, shard1Size, mmap)
	if err != nil {
		return nil, err
	}
	paths, err := shardPaths(shard1Path, count)
	if err != nil {
		_ = shard1Closer.Close()
		return nil, err
	}
	if len(paths) == 0 || paths[0] != shard1Path {
		_ = shard1Closer.Close()
		return nil, fmt.Errorf("gguf: shard path derivation mismatch (%s vs %s)", paths[0], shard1Path)
	}

	// Merge view: shard 1's metadata/config + tensors from every shard, in order.
	tensors := make([]TensorInfo, 0, len(shard1GG.Tensors))
	readerFor := make([]io.ReaderAt, 0, len(shard1GG.Tensors))
	sizeFor := make([]int64, 0, len(shard1GG.Tensors))
	dataFor := make([][]byte, 0, len(shard1GG.Tensors))
	seen := make(map[string]bool, len(shard1GG.Tensors))
	for _, t := range shard1GG.Tensors {
		if seen[t.Name] {
			_ = shard1Closer.Close()
			return nil, fmt.Errorf("gguf: duplicate tensor %s within shard 1", t.Name)
		}
		seen[t.Name] = true
		tensors = append(tensors, t)
		readerFor = append(readerFor, shard1R)
		sizeFor = append(sizeFor, shard1Size)
		dataFor = append(dataFor, shard1Data)
	}
	closers := []io.Closer{shard1Closer}

	for i := 2; i <= count; i++ {
		p := paths[i-1]
		pf, gg, psz, err := openAndRead(p)
		if err != nil {
			closeAll(closers)
			return nil, fmt.Errorf("gguf: open shard %d (%s): %w", i, p, err)
		}
		r, sz, closer, data, err := retainShardReader(p, pf, psz, mmap)
		if err != nil {
			closeAll(closers)
			return nil, fmt.Errorf("gguf: open shard %d (%s): %w", i, p, err)
		}
		closers = append(closers, closer)
		if no, ok := gg.Uint64("split.no"); !validShardNo(no, ok, i) {
			closeAll(closers)
			return nil, fmt.Errorf("gguf: shard %s declares split.no=%d, want %d or %d", p, no, i-1, i)
		}
		// Every shard must agree on the set size. A shard declaring a different
		// split.count than the config shard means the directory is not one
		// consistent set; refuse rather than merge a partial model.
		if sc, ok := gg.Uint64("split.count"); !ok || int(sc) != count {
			closeAll(closers)
			return nil, fmt.Errorf("gguf: shard %s declares split.count=%d, want %d (the config shard's total)", p, sc, count)
		}
		for _, t := range gg.Tensors {
			if seen[t.Name] {
				closeAll(closers)
				return nil, fmt.Errorf("gguf: duplicate tensor %s across shards", t.Name)
			}
			seen[t.Name] = true
			tensors = append(tensors, t)
			readerFor = append(readerFor, r)
			sizeFor = append(sizeFor, sz)
			dataFor = append(dataFor, data)
		}
	}

	merged := *shard1GG
	merged.Tensors = tensors
	ws, err := NewWeightSource(&merged, shard1R, shard1Size)
	if err != nil {
		closeAll(closers)
		return nil, err
	}
	ws.readerFor = readerFor
	ws.sizeFor = sizeFor
	ws.dataFor = dataFor
	ws.data = shard1Data
	ws.closers = closers
	return ws, nil
}

func closeAll(closers []io.Closer) {
	for _, c := range closers {
		_ = c.Close()
	}
}
