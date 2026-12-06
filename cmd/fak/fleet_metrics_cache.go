package main

import (
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"

	"github.com/anthony-chaudhary/fak/internal/gatewayusageledger"
	"github.com/anthony-chaudhary/fak/internal/guardsessions"
	"github.com/anthony-chaudhary/fak/internal/pathutil"
	"github.com/anthony-chaudhary/fak/internal/sessionjournal"
	"github.com/anthony-chaudhary/fak/internal/sessionregistry"
	"github.com/anthony-chaudhary/fak/internal/usagelog"
)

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

type fleetMetricsCache struct {
	mu sync.Mutex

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
}

func newFleetMetricsCache() *fleetMetricsCache {
	return &fleetMetricsCache{}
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
