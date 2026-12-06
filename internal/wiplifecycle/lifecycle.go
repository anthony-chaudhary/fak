package wiplifecycle

import (
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"time"

	"github.com/anthony-chaudhary/fak/internal/wipinventory"
)

const (
	Schema               = "fak-wip-lifecycle/1"
	storeName            = "fak-wip-lifecycle"
	receiptFile          = "receipt.json"
	DefaultMaxOperations = 100
	DefaultMaxAge        = 7 * 24 * time.Hour
	DefaultMaxTotalBytes = 128 << 20
	DefaultMinProtectAge = time.Hour
	DefaultStaleTmpAge   = time.Hour
)

type RetentionPolicy struct {
	MaxOperations int
	MaxAge        time.Duration
	MaxTotalBytes int64
	MinProtectAge time.Duration
	StaleTmpAge   time.Duration
}

type PruneResult struct {
	RemovedOperations int
	RemovedTempDirs   int
	ReclaimedBytes    int64
}

func DefaultRetentionPolicy() RetentionPolicy {
	return RetentionPolicy{
		MaxOperations: DefaultMaxOperations,
		MaxAge:        DefaultMaxAge,
		MaxTotalBytes: DefaultMaxTotalBytes,
		MinProtectAge: DefaultMinProtectAge,
		StaleTmpAge:   DefaultStaleTmpAge,
	}
}

type Capture struct {
	Known      bool     `json:"known"`
	Artifact   string   `json:"artifact,omitempty"`
	ObservedAt string   `json:"observed_at,omitempty"`
	Error      string   `json:"error,omitempty"`
	Focus      string   `json:"focus,omitempty"`
	Advisory   []string `json:"advisory,omitempty"`
}

type Diagnostic struct {
	Code        string `json:"code"`
	OperationID string `json:"operation_id"`
	Path        string `json:"path"`
	Error       string `json:"error"`
}

type ListResult struct {
	Receipts    []Receipt    `json:"receipts"`
	Diagnostics []Diagnostic `json:"diagnostics"`
}

type Receipt struct {
	Schema      string  `json:"schema"`
	OperationID string  `json:"operation_id"`
	Kind        string  `json:"kind"`
	Repository  string  `json:"repository"`
	StartedAt   string  `json:"started_at"`
	FinishedAt  string  `json:"finished_at,omitempty"`
	Before      Capture `json:"before"`
	After       Capture `json:"after"`
	ReceiptPath string  `json:"receipt_path"`
}

func NewID(now time.Time) (string, error) {
	var suffix [6]byte
	if _, err := rand.Read(suffix[:]); err != nil {
		return "", err
	}
	return now.UTC().Format("20060102T150405.000000000Z") + "-" + hex.EncodeToString(suffix[:]), nil
}

func Begin(root, kind, id string, now time.Time) (Receipt, error) {
	return BeginWithRunner(root, kind, id, now, wipinventory.GitRunner{})
}

// BeginWithRunner captures the before inventory through the caller's git
// runner. Bounded operational callers use this seam to keep lifecycle evidence
// inside the same wall-clock contract as the mutation it brackets.
func BeginWithRunner(root, kind, id string, now time.Time, runner wipinventory.Runner, opts ...wipinventory.Options) (Receipt, error) {
	root, err := filepath.Abs(root)
	if err != nil {
		return Receipt{}, err
	}
	kind = strings.TrimSpace(kind)
	if kind == "" {
		return Receipt{}, errors.New("lifecycle kind is required")
	}
	if id == "" {
		id, err = NewID(now)
		if err != nil {
			return Receipt{}, err
		}
	}
	if !validID(id) {
		return Receipt{}, fmt.Errorf("invalid lifecycle operation id %q", id)
	}
	dir, err := operationDir(root, id, runner)
	if err != nil {
		return Receipt{}, err
	}
	store := filepath.Dir(dir)
	if err := os.MkdirAll(store, 0o755); err != nil {
		return Receipt{}, err
	}
	if _, err := os.Stat(dir); err == nil {
		return Receipt{}, fmt.Errorf("lifecycle operation %q already exists", id)
	} else if !errors.Is(err, os.ErrNotExist) {
		return Receipt{}, err
	}
	staging, err := os.MkdirTemp(store, ".operation-*.tmp")
	if err != nil {
		return Receipt{}, err
	}
	defer os.RemoveAll(staging)
	receipt := Receipt{
		Schema: Schema, OperationID: id, Kind: kind, Repository: filepath.ToSlash(root),
		StartedAt: now.UTC().Format(time.RFC3339Nano), ReceiptPath: filepath.ToSlash(filepath.Join(dir, receiptFile)),
	}
	receipt.Before = capture(root, filepath.Join(staging, "before.json"), now, runner, opts...)
	receipt.Before.Artifact = filepath.ToSlash(filepath.Join(dir, "before.json"))
	if err := writeReceiptAt(filepath.Join(staging, receiptFile), receipt); err != nil {
		return receipt, err
	}
	if err := os.Rename(staging, dir); err != nil {
		return receipt, err
	}
	_, _ = pruneStore(store, now, id, DefaultRetentionPolicy())
	return receipt, nil
}

func Finish(root, id string, now time.Time) (Receipt, error) {
	return FinishWithRunner(root, id, now, wipinventory.GitRunner{})
}

// FinishWithRunner captures the after inventory through the same runner used
// for BeginWithRunner.
func FinishWithRunner(root, id string, now time.Time, runner wipinventory.Runner) (Receipt, error) {
	dir, err := operationDir(root, id, runner)
	if err != nil {
		return Receipt{}, err
	}
	receipt, err := Read(filepath.Join(dir, receiptFile))
	if err != nil {
		return Receipt{}, err
	}
	receipt.After = capture(root, filepath.Join(dir, "after.json"), now, runner)
	receipt.FinishedAt = now.UTC().Format(time.RFC3339Nano)
	if err := writeReceipt(receipt); err != nil {
		return receipt, err
	}
	_, _ = pruneStore(filepath.Dir(dir), now, id, DefaultRetentionPolicy())
	return receipt, nil
}

func Read(path string) (Receipt, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return Receipt{}, err
	}
	var receipt Receipt
	if err := json.Unmarshal(b, &receipt); err != nil {
		return Receipt{}, err
	}
	if receipt.Schema != Schema {
		return Receipt{}, fmt.Errorf("unsupported lifecycle receipt schema %q", receipt.Schema)
	}
	return receipt, nil
}

// List returns every durable lifecycle receipt in newest-first order and fails
// on malformed evidence. Mutation and restore callers use this strict view.
func List(root string) ([]Receipt, error) {
	result, err := ListWithDiagnostics(root)
	if err != nil {
		return nil, err
	}
	if len(result.Diagnostics) > 0 {
		diagnostic := result.Diagnostics[0]
		return nil, fmt.Errorf("read lifecycle receipt %s: %s", diagnostic.OperationID, diagnostic.Error)
	}
	return result.Receipts, nil
}

// ListWithDiagnostics retains valid history while reporting every corrupt sibling
// deterministically. It never deletes or repairs lifecycle evidence.
func ListWithDiagnostics(root string) (ListResult, error) {
	store, err := storeDir(root, wipinventory.GitRunner{})
	if err != nil {
		return ListResult{}, err
	}
	entries, err := os.ReadDir(store)
	if errors.Is(err, os.ErrNotExist) {
		return ListResult{Receipts: []Receipt{}, Diagnostics: []Diagnostic{}}, nil
	}
	if err != nil {
		return ListResult{}, err
	}
	result := ListResult{
		Receipts:    make([]Receipt, 0, len(entries)),
		Diagnostics: make([]Diagnostic, 0),
	}
	for _, entry := range entries {
		if !entry.IsDir() || !validID(entry.Name()) {
			continue
		}
		path := filepath.Join(store, entry.Name(), receiptFile)
		receipt, err := Read(path)
		if err != nil {
			code := "MALFORMED_RECEIPT"
			if errors.Is(err, os.ErrNotExist) {
				code = "MISSING_RECEIPT"
			}
			result.Diagnostics = append(result.Diagnostics, Diagnostic{
				Code: code, OperationID: entry.Name(), Path: filepath.ToSlash(path), Error: err.Error(),
			})
			continue
		}
		result.Receipts = append(result.Receipts, receipt)
	}
	sortReceipts(result.Receipts)
	sort.Slice(result.Diagnostics, func(i, j int) bool {
		if result.Diagnostics[i].OperationID == result.Diagnostics[j].OperationID {
			return result.Diagnostics[i].Code < result.Diagnostics[j].Code
		}
		return result.Diagnostics[i].OperationID < result.Diagnostics[j].OperationID
	})
	return result, nil
}

func sortReceipts(receipts []Receipt) {
	sort.Slice(receipts, func(i, j int) bool {
		left := receipts[i].FinishedAt
		if left == "" {
			left = receipts[i].StartedAt
		}
		right := receipts[j].FinishedAt
		if right == "" {
			right = receipts[j].StartedAt
		}
		if left == right {
			return receipts[i].OperationID < receipts[j].OperationID
		}
		return left > right
	})
}

func capture(root, path string, now time.Time, runner wipinventory.Runner, opts ...wipinventory.Options) Capture {
	rep := wipinventory.Collect(root, now, runner, opts...)
	b, err := rep.JSON()
	if err == nil {
		err = atomicWrite(path, append(b, '\n'))
	}
	capture := Capture{Known: err == nil && len(rep.Errors) == 0, Artifact: filepath.ToSlash(path), ObservedAt: rep.ObservedAt.Format(time.RFC3339Nano)}
	if rep.Focus != nil {
		capture.Focus = rep.Focus.Path
		capture.Known = err == nil && rep.Focus.Tracked.Known && rep.Focus.Untracked.Known
		for _, diagnostic := range rep.Errors {
			if !strings.HasPrefix(diagnostic, "checkout "+rep.Focus.Path+": ") {
				capture.Advisory = append(capture.Advisory, diagnostic)
			}
		}
		if err != nil {
			capture.Error = err.Error()
		} else if !capture.Known {
			capture.Error = "target checkout is unknown: " + strings.TrimSpace(rep.Focus.Tracked.Error+" "+rep.Focus.Untracked.Error)
		}
		return capture
	}
	if err != nil {
		capture.Error = err.Error()
	} else if len(rep.Errors) > 0 {
		capture.Error = strings.Join(rep.Errors, "; ")
	}
	return capture
}

func writeReceipt(receipt Receipt) error {
	return writeReceiptAt(filepath.FromSlash(receipt.ReceiptPath), receipt)
}

func writeReceiptAt(path string, receipt Receipt) error {
	b, err := json.MarshalIndent(receipt, "", "  ")
	if err != nil {
		return err
	}
	return atomicWrite(path, append(b, '\n'))
}

func atomicWrite(path string, body []byte) error {
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return err
	}
	tmp, err := os.CreateTemp(filepath.Dir(path), ".capture-*.tmp")
	if err != nil {
		return err
	}
	name := tmp.Name()
	defer os.Remove(name)
	if _, err = tmp.Write(body); err == nil {
		err = tmp.Sync()
	}
	if closeErr := tmp.Close(); err == nil {
		err = closeErr
	}
	if err != nil {
		return err
	}
	if removeErr := os.Remove(path); removeErr != nil && !errors.Is(removeErr, os.ErrNotExist) {
		return removeErr
	}
	return os.Rename(name, path)
}

func operationDir(root, id string, runner wipinventory.Runner) (string, error) {
	if !validID(id) {
		return "", fmt.Errorf("invalid lifecycle operation id %q", id)
	}
	store, err := storeDir(root, runner)
	if err != nil {
		return "", err
	}
	return filepath.Join(store, id), nil
}

func storeDir(root string, runner wipinventory.Runner) (string, error) {
	gitPath, err := runner.Run(root, "rev-parse", "--git-path", storeName)
	if err != nil {
		return "", err
	}
	store := strings.TrimSpace(string(gitPath))
	if !filepath.IsAbs(store) {
		store = filepath.Join(root, store)
	}
	return store, nil
}

func validID(id string) bool {
	return id != "" && id == filepath.Base(id) && id != "." && id != ".." && !strings.ContainsAny(id, `/\\`)
}

func Prune(root string, now time.Time, policy RetentionPolicy) (PruneResult, error) {
	return PruneWithRunner(root, now, policy, wipinventory.GitRunner{})
}

func PruneWithRunner(root string, now time.Time, policy RetentionPolicy, runner wipinventory.Runner) (PruneResult, error) {
	store, err := storeDir(root, runner)
	if err != nil {
		return PruneResult{}, err
	}
	return PruneStore(store, now, policy)
}

func PruneStore(store string, now time.Time, policy RetentionPolicy) (PruneResult, error) {
	return pruneStore(store, now, "", policy)
}

type storedOperation struct {
	name      string
	path      string
	timestamp time.Time
	bytes     int64
	protected bool
}

func pruneStore(store string, now time.Time, protectedID string, policy RetentionPolicy) (PruneResult, error) {
	if now.IsZero() {
		now = time.Now()
	}
	entries, err := os.ReadDir(store)
	if errors.Is(err, os.ErrNotExist) {
		return PruneResult{}, nil
	}
	if err != nil {
		return PruneResult{}, err
	}
	var result PruneResult
	ops := make([]storedOperation, 0, len(entries))
	for _, entry := range entries {
		if !entry.IsDir() {
			continue
		}
		name := entry.Name()
		path := filepath.Join(store, name)
		if isStagingTempDir(name) {
			if policy.StaleTmpAge > 0 {
				info, infoErr := entry.Info()
				if infoErr == nil && now.Sub(newestDirModTime(path, info.ModTime())) >= policy.StaleTmpAge {
					size := dirSize(path)
					if removeErr := os.RemoveAll(path); removeErr == nil {
						result.RemovedTempDirs++
						result.ReclaimedBytes += size
					}
				}
			}
			continue
		}
		if strings.HasPrefix(name, ".") || !validID(name) {
			continue
		}
		info, infoErr := entry.Info()
		if infoErr != nil {
			continue
		}
		receipt, receiptErr := Read(filepath.Join(path, receiptFile))
		inFlight := receiptErr == nil && strings.TrimSpace(receipt.FinishedAt) == ""
		ts := operationTimestampFromReceipt(receipt, receiptErr, name, info)
		protected := inFlight || name == protectedID || (policy.MinProtectAge > 0 && now.Sub(ts) < policy.MinProtectAge)
		ops = append(ops, storedOperation{
			name:      name,
			path:      path,
			timestamp: ts,
			bytes:     dirSize(path),
			protected: protected,
		})
	}
	sort.Slice(ops, func(i, j int) bool {
		if ops[i].timestamp.Equal(ops[j].timestamp) {
			return ops[i].name > ops[j].name
		}
		return ops[i].timestamp.After(ops[j].timestamp)
	})
	keptCount := 0
	var keptBytes int64
	byteBudgetExceeded := false
	for _, op := range ops {
		if op.protected {
			keptCount++
			keptBytes += op.bytes
			continue
		}
		expired := policy.MaxAge > 0 && now.Sub(op.timestamp) > policy.MaxAge
		overCount := policy.MaxOperations > 0 && keptCount >= policy.MaxOperations
		overBytes := policy.MaxTotalBytes > 0 && (byteBudgetExceeded || keptBytes+op.bytes > policy.MaxTotalBytes)
		if overBytes {
			byteBudgetExceeded = true
		}
		if expired || overCount || overBytes {
			if removeErr := os.RemoveAll(op.path); removeErr == nil {
				result.RemovedOperations++
				result.ReclaimedBytes += op.bytes
			}
			continue
		}
		keptCount++
		keptBytes += op.bytes
	}
	return result, nil
}

func isStagingTempDir(name string) bool {
	return strings.HasPrefix(name, ".operation-") && strings.HasSuffix(name, ".tmp")
}

func operationTimestamp(dirPath, name string, info os.FileInfo) time.Time {
	receipt, err := Read(filepath.Join(dirPath, receiptFile))
	return operationTimestampFromReceipt(receipt, err, name, info)
}

func operationTimestampFromReceipt(receipt Receipt, err error, name string, info os.FileInfo) time.Time {
	if err == nil {
		if receipt.FinishedAt != "" {
			if parsed, parseErr := time.Parse(time.RFC3339Nano, receipt.FinishedAt); parseErr == nil {
				return parsed
			}
		}
		if receipt.StartedAt != "" {
			if parsed, parseErr := time.Parse(time.RFC3339Nano, receipt.StartedAt); parseErr == nil {
				return parsed
			}
		}
	}
	if idx := strings.IndexByte(name, '-'); idx > 0 {
		if parsed, parseErr := time.Parse("20060102T150405.000000000Z", name[:idx]); parseErr == nil {
			return parsed
		}
	}
	return info.ModTime()
}

func newestDirModTime(path string, dirMtime time.Time) time.Time {
	newest := dirMtime
	_ = filepath.WalkDir(path, func(_ string, d os.DirEntry, err error) error {
		if err != nil {
			return nil
		}
		if info, infoErr := d.Info(); infoErr == nil && info.ModTime().After(newest) {
			newest = info.ModTime()
		}
		return nil
	})
	return newest
}

func dirSize(path string) int64 {
	var total int64
	_ = filepath.WalkDir(path, func(_ string, d os.DirEntry, err error) error {
		if err != nil || d.IsDir() {
			return nil
		}
		if info, infoErr := d.Info(); infoErr == nil {
			total += info.Size()
		}
		return nil
	})
	return total
}
