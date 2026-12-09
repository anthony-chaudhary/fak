package main

import (
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"

	"github.com/anthony-chaudhary/fak/internal/cachevalueledger"
	"github.com/anthony-chaudhary/fak/internal/fleetmetrics"
	"github.com/anthony-chaudhary/fak/internal/gatewayusageledger"
	"github.com/anthony-chaudhary/fak/internal/guardsessions"
	"github.com/anthony-chaudhary/fak/internal/pathutil"
	"github.com/anthony-chaudhary/fak/internal/providercost"
	"github.com/anthony-chaudhary/fak/internal/session"
	"github.com/anthony-chaudhary/fak/internal/sessionjournal"
	"github.com/anthony-chaudhary/fak/internal/sessionregistry"
	"github.com/anthony-chaudhary/fak/internal/usagelog"
)

const defaultFleetMetricsTTL = 15 * time.Second

var fleetMeasureCommitThroughput = fleetmetrics.MeasureCommitThroughput

type liveInventoryKey struct {
	registryPath     string
	guardRegistryDir string
	fleet            bool
	remote           string
	staleWindow      time.Duration
}

type fleetFileStat struct {
	path    string
	exists  bool
	size    int64
	modUnix int64
}

func statFleetFile(path string) (fleetFileStat, error) {
	st := fleetFileStat{path: path}
	if path == "" {
		return st, nil
	}
	info, err := os.Stat(path)
	if err != nil {
		if os.IsNotExist(err) {
			return st, nil
		}
		return st, err
	}
	st.exists = true
	st.size = info.Size()
	st.modUnix = info.ModTime().UnixNano()
	return st, nil
}

type cachedRepoPulseFile struct {
	size    int64
	modUnix int64
	gen     uint64
	receipt parsedRepoPulseReceipt
}

type fleetMetricsCache struct {
	mu  sync.Mutex
	ttl time.Duration

	commitValid    bool
	commitRoot     string
	commitAt       time.Time
	commitResult   fleetmetrics.CommitThroughput
	commitMeasures int

	liveValid    bool
	liveKey      liveInventoryKey
	liveAt       time.Time
	liveInv      sessionInventory
	liveByID     map[string]session.Descriptor
	liveReadable bool
	liveReads    int

	providerCostValid bool
	providerCostStat  fleetFileStat
	providerCostData  []providercost.Row
	providerCostOK    bool
	providerCostReads int

	cacheValueValid bool
	cacheValueStat  fleetFileStat
	cacheValueData  []cachevalueledger.Row
	cacheValueReads int

	journalPath   string
	journalFolder *sessionjournal.IncrementalFolder

	regValid    bool
	regStat     fleetFileStat
	regRecords  []sessionregistry.Record
	regReadable bool
	regReads    int

	usageValid   bool
	usageStat    fleetFileStat
	usageSince   string
	usageFold    fleetUsageFold
	usageDropped int
	usageReads   int

	guardValid bool
	guardStat  fleetFileStat
	guardRows  []guardsessions.Row
	guardReads int

	cliValid    bool
	cliStat     fleetFileStat
	cliProj     usagelog.MetricProjection
	cliReadable bool
	cliReads    int

	repoPulseDir         string
	repoPulseDurableDir  string
	repoPulseDirResolved bool
	repoPulseGen         uint64
	repoPulseFiles       map[string]cachedRepoPulseFile
	repoPulseFileReads   int
	repoPulseBytesRead   int64
	repoPulseDirResolves int
}

func newFleetMetricsCache() *fleetMetricsCache {
	return &fleetMetricsCache{ttl: defaultFleetMetricsTTL}
}

func (c *fleetMetricsCache) ttlDuration() time.Duration {
	if c.ttl > 0 {
		return c.ttl
	}
	return defaultFleetMetricsTTL
}

func (c *fleetMetricsCache) commitThroughput(root string, now time.Time) fleetmetrics.CommitThroughput {
	c.mu.Lock()
	defer c.mu.Unlock()

	if c.commitValid && c.commitRoot == root {
		if age := now.Sub(c.commitAt); age >= 0 && age < c.ttlDuration() {
			return c.commitResult
		}
	}
	res := fleetMeasureCommitThroughput(root, now)
	c.commitValid = true
	c.commitRoot = root
	c.commitAt = now
	c.commitResult = res
	c.commitMeasures++
	return res
}

func (c *fleetMetricsCache) liveInventory(s fleetMetricsSources, now time.Time) (sessionInventory, map[string]session.Descriptor, bool) {
	key := liveInventoryKey{
		registryPath:     strings.TrimSpace(s.registryPath),
		guardRegistryDir: strings.TrimSpace(s.guardRegistryDir),
		fleet:            s.fleet,
		remote:           strings.TrimSpace(s.remote),
		staleWindow:      s.staleWindow,
	}
	c.mu.Lock()
	if c.liveValid && c.liveKey == key {
		if age := now.Sub(c.liveAt); age >= 0 && age < c.ttlDuration() {
			inv, byID, readable := c.liveInv, c.liveByID, c.liveReadable
			c.mu.Unlock()
			return inv, byID, readable
		}
	}
	c.mu.Unlock()

	inv, byID, readable := s.computeLiveInventory(now)

	c.mu.Lock()
	c.liveValid = true
	c.liveKey = key
	c.liveAt = now
	c.liveInv = inv
	c.liveByID = byID
	c.liveReadable = readable
	c.liveReads++
	c.mu.Unlock()
	return inv, byID, readable
}

func (c *fleetMetricsCache) providerCost(path string) ([]providercost.Row, bool) {
	if path == "" {
		return nil, false
	}
	st, statErr := statFleetFile(path)

	c.mu.Lock()
	defer c.mu.Unlock()

	if statErr == nil && c.providerCostValid && c.providerCostStat == st {
		return c.providerCostData, c.providerCostOK
	}
	rows, err := providercost.Read(path)
	c.providerCostReads++
	if err != nil {
		c.providerCostData = nil
		c.providerCostOK = false
		c.providerCostStat = st
		c.providerCostValid = statErr == nil
		return nil, false
	}
	c.providerCostData = rows
	c.providerCostOK = true
	c.providerCostStat = st
	c.providerCostValid = statErr == nil
	return rows, true
}

func (c *fleetMetricsCache) cacheValueRows(path string) []cachevalueledger.Row {
	if path == "" {
		return nil
	}
	st, statErr := statFleetFile(path)

	c.mu.Lock()
	defer c.mu.Unlock()

	if statErr == nil && c.cacheValueValid && c.cacheValueStat == st {
		return c.cacheValueData
	}
	rows := cachevalueledger.ReadLedgerFile(path)
	c.cacheValueReads++
	c.cacheValueData = rows
	c.cacheValueStat = st
	c.cacheValueValid = statErr == nil
	return rows
}

func (c *fleetMetricsCache) registrationInventory(s fleetMetricsSources) ([]sessionregistry.Record, bool) {
	path := strings.TrimSpace(s.registrationLedger)
	if path == "" {
		return nil, true
	}
	expanded := pathutil.ExpandTilde(path)
	st, statErr := statFleetFile(expanded)

	c.mu.Lock()
	defer c.mu.Unlock()

	if statErr == nil && c.regValid && c.regStat == st {
		return c.regRecords, c.regReadable
	}

	usesJournal := strings.TrimSpace(os.Getenv("FAK_SESSION_REGISTRY")) == "" &&
		filepath.Clean(expanded) == filepath.Clean(sessionjournal.DefaultPath())
	if usesJournal {
		if c.journalFolder == nil || c.journalPath != expanded {
			c.journalPath = expanded
			c.journalFolder = sessionjournal.NewIncrementalFolder(expanded)
		}
		sessions, err := c.journalFolder.Load()
		if err != nil {
			s.note("read child-registration ledger %s: %v (goal families fold to zero)", path, err)
			c.regValid = false
			return nil, false
		}
		c.regReads++
		c.regRecords = sessionregistry.RecordsFromJournalSessions(sessions)
		c.regReadable = true
		c.regStat = st
		c.regValid = statErr == nil
		return c.regRecords, true
	}

	rows, err := (sessionregistry.Store{Path: expanded}).ReadAll()
	if err != nil {
		s.note("read child-registration ledger %s: %v (goal families fold to zero)", path, err)
		c.regValid = false
		return nil, false
	}
	c.regReads++
	c.regRecords = rows
	c.regReadable = true
	c.regStat = st
	c.regValid = statErr == nil
	return c.regRecords, true
}

func (c *fleetMetricsCache) gatewayUsage(path, since string) (fleetUsageFold, int) {
	st, statErr := statFleetFile(path)

	c.mu.Lock()
	defer c.mu.Unlock()

	if statErr == nil && c.usageValid && c.usageStat == st && c.usageSince == since {
		return c.usageFold, c.usageDropped
	}
	usageRows, dupDropped := gatewayusageledger.DedupeByKey(filterGatewayUsageSince(gatewayusageledger.ReadLedgerFile(path), since))
	fold := foldFleetUsage(usageRows)
	c.usageReads++
	c.usageFold = fold
	c.usageDropped = dupDropped
	c.usageSince = since
	c.usageStat = st
	c.usageValid = statErr == nil
	return fold, dupDropped
}

func (c *fleetMetricsCache) guardSessionRows(dir string) []guardsessions.Row {
	indexPath := guardsessions.IndexPath(pathutil.ExpandTilde(dir))
	st, statErr := statFleetFile(indexPath)

	c.mu.Lock()
	defer c.mu.Unlock()

	if statErr == nil && c.guardValid && c.guardStat == st {
		return c.guardRows
	}
	rows := guardsessions.LoadFile(indexPath)
	c.guardReads++
	c.guardRows = rows
	c.guardStat = st
	c.guardValid = statErr == nil
	return rows
}

func (c *fleetMetricsCache) cliUsageExposition(path string, now time.Time) string {
	st, statErr := statFleetFile(path)

	c.mu.Lock()
	var proj usagelog.MetricProjection
	var readable bool
	if statErr == nil && c.cliValid && c.cliStat == st {
		proj = c.cliProj
		readable = c.cliReadable
	} else {
		p, err := usagelog.FoldPath(path, usagelog.MetricOptions{})
		c.cliReads++
		if err != nil {
			c.cliValid = false
			readable = false
		} else {
			c.cliProj = p
			c.cliReadable = true
			c.cliStat = st
			c.cliValid = statErr == nil
			proj = p
			readable = true
		}
	}
	c.mu.Unlock()

	return formatFleetCLIUsageExposition(proj, readable, now)
}

func (c *fleetMetricsCache) repoPulseTotals(dir string) dispatchRepoPulseTotals {
	c.mu.Lock()
	defer c.mu.Unlock()

	if !c.repoPulseDirResolved || c.repoPulseDir != dir {
		c.repoPulseDir = dir
		c.repoPulseDurableDir = dispatchRepoPulseLedgerDir(dir)
		c.repoPulseDirResolved = true
		c.repoPulseDirResolves++
		c.repoPulseFiles = nil
	}
	if c.repoPulseFiles == nil {
		c.repoPulseFiles = make(map[string]cachedRepoPulseFile)
	}
	c.repoPulseGen++
	gen := c.repoPulseGen

	dirs := []string{dir}
	if c.repoPulseDurableDir != "" && c.repoPulseDurableDir != dir {
		dirs = append(dirs, c.repoPulseDurableDir)
	}

	var out dispatchRepoPulseTotals
	seen := make(map[string]bool)
	for _, receiptDir := range dirs {
		entries, err := os.ReadDir(receiptDir)
		if err != nil {
			continue
		}
		for _, entry := range entries {
			if entry.IsDir() || !strings.HasSuffix(entry.Name(), ".json") {
				continue
			}
			fullPath := filepath.Join(receiptDir, entry.Name())
			info, err := entry.Info()
			if err != nil {
				continue
			}
			size := info.Size()
			modUnix := info.ModTime().UnixNano()
			cached, ok := c.repoPulseFiles[fullPath]
			if !ok || cached.size != size || cached.modUnix != modUnix {
				b, err := os.ReadFile(fullPath)
				if err != nil {
					continue
				}
				c.repoPulseFileReads++
				c.repoPulseBytesRead += int64(len(b))
				cached = cachedRepoPulseFile{
					size:    size,
					modUnix: modUnix,
					receipt: parseDispatchRepoPulseReceipt(entry.Name(), b),
				}
			}
			cached.gen = gen
			c.repoPulseFiles[fullPath] = cached
			if !cached.receipt.valid {
				continue
			}
			if seen[cached.receipt.key] {
				out.DuplicateRows++
				continue
			}
			seen[cached.receipt.key] = true
			out.Launches++
			out.SavedTokens += cached.receipt.savedTokens
			out.ToolTurnsSkipped += cached.receipt.toolTurnsSkipped
			out.JournalRows += cached.receipt.journalRows
		}
	}
	for p, f := range c.repoPulseFiles {
		if f.gen != gen {
			delete(c.repoPulseFiles, p)
		}
	}
	return out
}
