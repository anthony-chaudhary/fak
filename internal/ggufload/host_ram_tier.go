package ggufload

import (
	"fmt"
	"io"
	"os"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

const (
	HostRAMHeadroomMin = int64(4) << 30
	HostRAMHeadroomPct = 10
)

type HostRAMBudgetInfo struct {
	Budget        int64
	Total         int64
	Available     int64
	Known         bool
	Override      bool
	CgroupClamped bool
}

type HostRAMConfig struct {
	BudgetEnv   string
	ModelTag    string
	HeadroomMin int64
	HeadroomPct int64
	Probe       func() (total, avail int64, known bool)
	Lookup      func(string) (string, bool)
}

type HostRAMPlacement struct {
	RAMBudgetBytes       int64
	RAMAvailableBytes    int64
	RAMBytes             int64
	NVMeBytes            int64
	RAMNeededForAllBytes int64
	RAMLayers            int
	NVMeLayers           int
	InRAM                []bool
}

type HostRAMKVTier struct {
	Config HostRAMConfig
}

func (t HostRAMKVTier) Budget() (HostRAMBudgetInfo, error) {
	return ComputeHostRAMBudget(t.Config)
}

func (t HostRAMKVTier) Plan(order []int, resident []bool, hostLayerBytes []int64, info HostRAMBudgetInfo) HostRAMPlacement {
	hMin, hPct := normalizeHostRAMHeadroom(t.Config.HeadroomMin, t.Config.HeadroomPct)
	return PlanHostRAMTier(order, resident, hostLayerBytes, info, hMin, hPct)
}

func normalizeHostRAMHeadroom(headroomMin, headroomPct int64) (int64, int64) {
	if headroomMin <= 0 {
		headroomMin = HostRAMHeadroomMin
	}
	if headroomPct <= 0 {
		headroomPct = HostRAMHeadroomPct
	}
	return headroomMin, headroomPct
}

func HostRAMHeadroom(total, headroomMin, headroomPct int64) int64 {
	hMin, hPct := normalizeHostRAMHeadroom(headroomMin, headroomPct)
	return max(hMin, total*hPct/100)
}

func ComputeHostRAMBudget(cfg HostRAMConfig) (HostRAMBudgetInfo, error) {
	var info HostRAMBudgetInfo
	if cfg.Probe != nil {
		total, avail, known := cfg.Probe()
		if known && avail >= 0 && avail != compute.FreeUnknown {
			info.Total, info.Available, info.Known = total, avail, true
			info.Budget = max(0, avail-HostRAMHeadroom(total, cfg.HeadroomMin, cfg.HeadroomPct))
		}
	}
	if cfg.BudgetEnv != "" && cfg.Lookup != nil {
		if v, ok := cfg.Lookup(cfg.BudgetEnv); ok && strings.TrimSpace(v) != "" {
			n, err := strconv.ParseInt(strings.TrimSpace(v), 10, 64)
			if err != nil || n < 0 {
				tag := cfg.ModelTag
				if tag == "" {
					tag = "host_ram_tier"
				}
				return info, fmt.Errorf("%s: %s=%q is not a non-negative byte count", tag, cfg.BudgetEnv, v)
			}
			info.Budget, info.Override = n, true
		}
	}
	return info, nil
}

func ApplyHostRAMCgroupClamp(info HostRAMBudgetInfo, clamped bool, headroomMin, headroomPct int64) HostRAMBudgetInfo {
	if !clamped || !info.Known {
		return info
	}
	info.CgroupClamped = true
	info.Total = min(info.Total, info.Available)
	if !info.Override {
		info.Budget = max(0, info.Available-HostRAMHeadroom(info.Total, headroomMin, headroomPct))
	}
	return info
}

func HostRAMNeededForAll(info HostRAMBudgetInfo, need, headroomMin, headroomPct int64) int64 {
	if need <= info.Budget {
		return 0
	}
	if info.Override || !info.Known || info.CgroupClamped {
		return need - info.Budget
	}
	hMin, hPct := normalizeHostRAMHeadroom(headroomMin, headroomPct)
	denom := 100 - hPct
	if denom <= 0 {
		return need - info.Budget
	}
	floor := need + hMin - info.Available
	pct := (need*100 + info.Total*hPct - info.Available*100 + denom - 1) / denom
	return max(0, floor, pct)
}

func PlanHostRAMTier(order []int, resident []bool, hostLayerBytes []int64, info HostRAMBudgetInfo, headroomMin, headroomPct int64) HostRAMPlacement {
	out := HostRAMPlacement{
		RAMBudgetBytes:    info.Budget,
		RAMAvailableBytes: -1,
		InRAM:             make([]bool, len(hostLayerBytes)),
	}
	if info.Known {
		out.RAMAvailableBytes = info.Available
	}
	var cold int64
	for _, i := range order {
		b := hostLayerBytes[i]
		if b == 0 || (resident != nil && resident[i]) {
			continue
		}
		cold += b
		if out.RAMBytes+b <= info.Budget {
			out.InRAM[i] = true
			out.RAMBytes += b
			out.RAMLayers++
			continue
		}
		out.NVMeBytes += b
		out.NVMeLayers++
	}
	out.RAMNeededForAllBytes = HostRAMNeededForAll(info, cold, headroomMin, headroomPct)
	return out
}

type HostRAMPrefetcher struct {
	stop    atomic.Bool
	done    chan struct{}
	touched atomic.Int64
	next    io.Closer
	once    sync.Once
	sink    *atomic.Uint64
	log     io.Writer
	tag     string
	lockEnv string
	lockFn  func([]byte) error
}

func StartHostRAMPrefetch(regions [][]byte, mlock bool, log io.Writer, tag, lockEnv string, advise func([][]byte), lockFn func([]byte) error, sink *atomic.Uint64, next io.Closer) *HostRAMPrefetcher {
	if log == nil {
		log = os.Stderr
	}
	if tag == "" {
		tag = "host_ram_tier"
	}
	if sink == nil {
		var local atomic.Uint64
		sink = &local
	}
	p := &HostRAMPrefetcher{
		done:    make(chan struct{}),
		next:    next,
		sink:    sink,
		log:     log,
		tag:     tag,
		lockEnv: lockEnv,
		lockFn:  lockFn,
	}
	go func() {
		defer close(p.done)
		if advise != nil {
			advise(regions)
		}
		if mlock && lockFn != nil && p.lock(regions) {
			return
		}
		p.run(regions)
	}()
	return p
}

func (p *HostRAMPrefetcher) TouchedBytes() int64 {
	return p.touched.Load()
}

func (p *HostRAMPrefetcher) run(regions [][]byte) {
	page := os.Getpagesize()
	const chunk = 1 << 20
	var sum uint64
	for _, r := range regions {
		for off := 0; off < len(r); off += chunk {
			if p.stop.Load() {
				p.sink.Add(sum)
				return
			}
			end := min(off+chunk, len(r))
			for i := off; i < end; i += page {
				sum += uint64(r[i])
			}
			p.touched.Add(int64(end - off))
		}
	}
	p.sink.Add(sum)
}

func (p *HostRAMPrefetcher) lock(regions [][]byte) bool {
	const chunk = 64 << 20
	for _, r := range regions {
		for off := 0; off < len(r); off += chunk {
			if p.stop.Load() {
				return true
			}
			end := min(off+chunk, len(r))
			if err := p.lockFn(r[off:end]); err != nil {
				fmt.Fprintf(p.log, "%s: %s=1: mlock after %d bytes: %v; continuing with page-touch prefetch\n",
					p.tag, p.lockEnv, p.touched.Load(), err)
				p.touched.Store(0)
				return false
			}
			p.touched.Add(int64(end - off))
		}
	}
	return true
}

func (p *HostRAMPrefetcher) Close() error {
	p.once.Do(func() {
		p.stop.Store(true)
		<-p.done
	})
	if p.next != nil {
		return p.next.Close()
	}
	return nil
}
