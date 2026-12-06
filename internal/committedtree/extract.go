package committedtree

import (
	"context"
	"os"
	"path/filepath"
	"runtime"
	"sync"
)

func extractPaths(ctx context.Context, repo, object, dir string, paths []string) error {
	return extractWithGitPaths(ctx, repo, object, dir, paths, gitCommand)
}

// extractWithGit materializes the whole tree of object into dir.
func extractWithGit(parentCtx context.Context, repo, object, dir string, command commandFactory) error {
	return extractWithGitPaths(parentCtx, repo, object, dir, nil, command)
}

// extractWithGitPaths writes the regular files under paths into dir. Symlinks
// and gitlinks are not materialized, and blob bytes are written as committed.
// Blobs are pipelined through one cat-file batch, so the cost is independent of
// per-object round trips.
func extractWithGitPaths(parentCtx context.Context, repo, object, dir string, paths []string, command commandFactory) error {
	entries, err := listTreeEntries(parentCtx, repo, object, paths, command, func(entry archiveEntry) error {
		if entry.gitMode == symlinkMode {
			return nil
		}
		_, err := safeJoin(dir, entry.path)
		return err
	})
	if err != nil {
		return err
	}
	files := make([]archiveEntry, 0, len(entries))
	targets := make([]string, 0, len(entries))
	seenDirs := make(map[string]struct{}, len(entries)/4+1)
	for _, entry := range entries {
		if entry.gitMode == symlinkMode {
			continue
		}
		target, err := safeJoin(dir, entry.path)
		if err != nil {
			return err
		}
		parent := filepath.Dir(target)
		if parent != dir {
			if _, ok := seenDirs[parent]; !ok {
				if parentCtx.Err() != nil {
					return extractionStopError(parentCtx)
				}
				if err := os.MkdirAll(parent, 0o755); err != nil {
					return err
				}
				seenDirs[parent] = struct{}{}
			}
		}
		files = append(files, entry)
		targets = append(targets, target)
	}
	if len(files) < 16 {
		return forEachBlob(parentCtx, repo, files, command, func(i int, data []byte) error {
			return writeBlobOnly(targets[i], files[i].gitMode, data)
		})
	}

	workers := runtime.GOMAXPROCS(0)
	if workers > 8 {
		workers = 8
	}
	if workers < 2 {
		workers = 2
	}
	type writeJob struct {
		idx  int
		data []byte
	}
	writeCtx, cancelWrite := context.WithCancel(parentCtx)
	defer cancelWrite()
	jobs := make(chan writeJob, 16)
	var errOnce sync.Once
	var firstErr error
	var wg sync.WaitGroup
	for w := 0; w < workers; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for job := range jobs {
				if writeCtx.Err() != nil {
					continue
				}
				if err := writeBlobOnly(targets[job.idx], files[job.idx].gitMode, job.data); err != nil {
					errOnce.Do(func() {
						firstErr = err
						cancelWrite()
					})
				}
			}
		}()
	}
	readErr := forEachBlob(writeCtx, repo, files, command, func(i int, data []byte) error {
		select {
		case jobs <- writeJob{idx: i, data: data}:
			return nil
		case <-writeCtx.Done():
			return writeCtx.Err()
		}
	})
	close(jobs)
	wg.Wait()
	if parentCtx.Err() != nil {
		return extractionStopError(parentCtx)
	}
	if firstErr != nil {
		return firstErr
	}
	return readErr
}

func writeBlobFile(root string, entry archiveEntry, data []byte) error {
	target, err := safeJoin(root, entry.path)
	if err != nil {
		return err
	}
	if err := os.MkdirAll(filepath.Dir(target), 0o755); err != nil {
		return err
	}
	return writeBlobOnly(target, entry.gitMode, data)
}

func writeBlobOnly(target, gitMode string, data []byte) error {
	perm := os.FileMode(0o644)
	if gitMode == executableFileMode {
		perm = 0o755
	}
	f, err := os.OpenFile(target, os.O_CREATE|os.O_TRUNC|os.O_WRONLY, perm|0o600)
	if err != nil {
		return err
	}
	_, writeErr := f.Write(data)
	closeErr := f.Close()
	if writeErr != nil {
		return writeErr
	}
	return closeErr
}
