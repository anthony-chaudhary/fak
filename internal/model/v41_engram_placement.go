package model

import (
	"errors"
	"fmt"
	"math"
	"regexp"
	"strconv"
	"strings"
)

var (
	ErrV41EngramHostTableUnknownLayout = errors.New("v41 engram host table: unknown layout")
	ErrV41EngramHostTableGeometry      = errors.New("v41 engram host table: invalid geometry")
	ErrV41EngramHostTableNotAdmitted   = errors.New("v41 engram host table: not admitted under selected layout")
	ErrV41EngramHugePageProbe          = errors.New("v41 engram host table: smaps probe failed")
	ErrV41EngramHugePageBacking        = errors.New("v41 engram host table: no huge-page backing evidence")
)

// V41EngramHostTableLayout names how one resident Engram host table is backed.
type V41EngramHostTableLayout int

const (
	V41EngramHostTableShared V41EngramHostTableLayout = iota
	V41EngramHostTableSharded
)

// String renders the layout in its accepted spelling.
func (l V41EngramHostTableLayout) String() string {
	switch l {
	case V41EngramHostTableShared:
		return "shared"
	case V41EngramHostTableSharded:
		return "per_rank"
	default:
		return fmt.Sprintf("layout(%d)", int(l))
	}
}

func ParseV41EngramHostTableLayout(spelling string) (V41EngramHostTableLayout, error) {
	switch spelling {
	case "", "shared":
		return V41EngramHostTableShared, nil
	case "per_rank":
		return V41EngramHostTableSharded, nil
	}
	return 0, fmt.Errorf("%w: %q", ErrV41EngramHostTableUnknownLayout, spelling)
}

type V41EngramHostTableRequest struct {
	Layout     string // requested layout spelling; "" selects the shared default
	TableBytes int64  // full resident extent of one copy
	Ranks      int    // TP ranks that will read the table
	HostBudget int64  // host bytes available to charge the table
}

// V41EngramHostTablePlacement is the selected, accounted placement.
type V41EngramHostTablePlacement struct {
	Layout       V41EngramHostTableLayout
	Copies       int   // shared: 1; sharded: Ranks
	Resident     int64 // Copies*TableBytes, charged against HostBudget
	LookupReduce bool
}

func SelectV41EngramHostTablePlacement(req V41EngramHostTableRequest) (V41EngramHostTablePlacement, error) {
	if req.TableBytes <= 0 || req.HostBudget < 0 {
		return V41EngramHostTablePlacement{}, fmt.Errorf("%w: table=%d budget=%d",
			ErrV41EngramHostTableGeometry, req.TableBytes, req.HostBudget)
	}
	if req.Ranks < 1 {
		return V41EngramHostTablePlacement{}, fmt.Errorf("%w: ranks=%d",
			ErrV41EngramHostTableGeometry, req.Ranks)
	}
	layout, err := ParseV41EngramHostTableLayout(req.Layout)
	if err != nil {
		return V41EngramHostTablePlacement{}, err
	}
	copies := 1
	if layout == V41EngramHostTableSharded {
		copies = req.Ranks
	}
	if int64(copies) > math.MaxInt64/req.TableBytes {
		return V41EngramHostTablePlacement{}, fmt.Errorf("%w: copies=%d x table=%d overflows",
			ErrV41EngramHostTableGeometry, copies, req.TableBytes)
	}
	resident := int64(copies) * req.TableBytes
	if resident > req.HostBudget {
		return V41EngramHostTablePlacement{}, fmt.Errorf("%w: layout=%s copies=%d resident=%d exceeds host budget=%d",
			ErrV41EngramHostTableNotAdmitted, layout.String(), copies, resident, req.HostBudget)
	}
	return V41EngramHostTablePlacement{
		Layout:       layout,
		Copies:       copies,
		Resident:     resident,
		LookupReduce: layout == V41EngramHostTableSharded,
	}, nil
}

const V41EngramHugePageMinRatio = 0.98

type V41EngramHugePageProbe struct {
	MappedKB int64
	HugeKB   int64
}

var v41EngramSmapsVMAPattern = regexp.MustCompile(`^([0-9a-f]+)-([0-9a-f]+) `)

func ProbeV41EngramHugePages(smaps string, addr uint64) (V41EngramHugePageProbe, error) {
	var probe V41EngramHugePageProbe
	inside := false
	for _, line := range strings.Split(smaps, "\n") {
		if m := v41EngramSmapsVMAPattern.FindStringSubmatch(line); m != nil {
			if inside {
				break // left the containing VMA
			}
			start, err1 := strconv.ParseUint(m[1], 16, 64)
			end, err2 := strconv.ParseUint(m[2], 16, 64)
			if err1 != nil || err2 != nil {
				return V41EngramHugePageProbe{}, fmt.Errorf("%w: malformed VMA header %q",
					ErrV41EngramHugePageProbe, line)
			}
			inside = start <= addr && addr < end
			continue
		}
		if !inside {
			continue
		}
		key, rest, ok := strings.Cut(line, ":")
		if !ok {
			continue
		}
		switch key {
		case "Rss", "AnonHugePages", "ShmemPmdMapped", "FilePmdMapped":
		default:
			continue
		}
		fields := strings.Fields(rest)
		if len(fields) == 0 {
			return V41EngramHugePageProbe{}, fmt.Errorf("%w: empty value for %q",
				ErrV41EngramHugePageProbe, key)
		}
		value, err := strconv.ParseInt(fields[0], 10, 64)
		if err != nil {
			return V41EngramHugePageProbe{}, fmt.Errorf("%w: bad value %q for %q",
				ErrV41EngramHugePageProbe, fields[0], key)
		}
		switch key {
		case "Rss":
			probe.MappedKB = value
		default:
			probe.HugeKB += value
		}
	}
	if !inside {
		return V41EngramHugePageProbe{}, fmt.Errorf("%w: no VMA contains address 0x%x",
			ErrV41EngramHugePageProbe, addr)
	}
	return probe, nil
}

func (p V41EngramHugePageProbe) Ratio() float64 {
	if p.MappedKB <= 0 {
		return 0
	}
	r := float64(p.HugeKB) / float64(p.MappedKB)
	if r < 0 {
		return 0
	}
	if r > 1 {
		return 1
	}
	return r
}

func (p V41EngramHugePageProbe) HugePageBacked(layout V41EngramHostTableLayout) (bool, error) {
	if p.MappedKB <= 0 {
		return false, fmt.Errorf("%w: probed VMA has no resident pages", ErrV41EngramHugePageBacking)
	}
	if layout != V41EngramHostTableSharded {
		return true, nil
	}
	return 100*p.HugeKB >= 98*p.MappedKB, nil
}

func V41EngramHostTableRequestFromBinding(binding V41EngramArtifactBinding, layout string, ranks int, hostBudget int64) (V41EngramHostTableRequest, error) {
	size, err := binding.HostTableExtent()
	if err != nil {
		return V41EngramHostTableRequest{}, fmt.Errorf("host table request from binding: %w", err)
	}
	return V41EngramHostTableRequest{Layout: layout, TableBytes: size, Ranks: ranks, HostBudget: hostBudget}, nil
}
