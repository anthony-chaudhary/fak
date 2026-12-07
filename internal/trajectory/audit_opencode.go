package trajectory

import (
	"context"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"hash"
	"io"
	"math"
	"os"
	"sort"
	"strings"
)

type OpenCodeSQLiteLimits struct {
	MaxBytes    int64
	MaxSessions int
	MaxRecords  int
	SinceMillis int64
	UntilMillis int64
}

type OpenCodeUsage struct {
	SessionID string       `json:"session_id"`
	MessageID string       `json:"message_id"`
	Model     string       `json:"model,omitempty"`
	Tokens    *AuditTokens `json:"tokens,omitempty"`
	Reasoning *int64       `json:"reasoning_tokens,omitempty"`
	Exact     bool         `json:"exact"`
	Source    string       `json:"source"`
}

type OpenCodeToolOutcome struct {
	SessionID string `json:"session_id"`
	MessageID string `json:"message_id"`
	PartID    string `json:"part_id"`
	CallID    string `json:"call_id"`
	Tool      string `json:"tool"`
	Status    string `json:"status"`
	Failed    bool   `json:"failed"`
}

type OpenCodeSQLiteResult struct {
	SourceSHA256   string                `json:"source_sha256"`
	BytesRead      int64                 `json:"bytes_read"`
	FileBytes      int64                 `json:"file_bytes"`
	Truncated      bool                  `json:"truncated"`
	LimitHit       string                `json:"limit_hit,omitempty"`
	SchemaVersion  string                `json:"schema_version"`
	WALPresent     bool                  `json:"wal_mode"`
	Sessions       []string              `json:"sessions"`
	Usage          []OpenCodeUsage       `json:"usage"`
	Tools          []OpenCodeToolOutcome `json:"tools"`
	Parsed         int                   `json:"parsed_records"`
	Unknown        int                   `json:"unknown_records"`
	UnknownReasons map[string]int        `json:"unknown_reasons,omitempty"`
}

var ErrOpenCodeSQLiteSchema = errors.New("opencode sqlite: unsupported schema")

var errSQLiteStopWalk = errors.New("sqlite stop walk")

func ReadOpenCodeSQLite(path string, lim OpenCodeSQLiteLimits) (OpenCodeSQLiteResult, error) {
	return ReadOpenCodeSQLiteContext(context.Background(), path, lim)
}

func ReadOpenCodeSQLiteContext(ctx context.Context, path string, lim OpenCodeSQLiteLimits) (OpenCodeSQLiteResult, error) {
	var res OpenCodeSQLiteResult
	f, err := os.OpenFile(path, os.O_RDONLY, 0)
	if err != nil {
		return res, err
	}
	defer f.Close()
	st, err := f.Stat()
	if err != nil {
		return res, err
	}
	return ReadOpenCodeSQLiteReaderAt(ctx, f, st.Size(), lim)
}

func ReadOpenCodeSQLiteReaderAt(ctx context.Context, r io.ReaderAt, fileSize int64, lim OpenCodeSQLiteLimits) (OpenCodeSQLiteResult, error) {
	var res OpenCodeSQLiteResult
	if ctx == nil {
		ctx = context.Background()
	}
	res.FileBytes = fileSize
	db, err := openSQLiteReader(ctx, r, fileSize, lim.MaxBytes)
	finalize := func() {
		if db == nil {
			return
		}
		res.BytesRead = db.bytesRead
		if db.bytesRead > 0 {
			res.SourceSHA256 = hex.EncodeToString(db.hash.Sum(nil))
		}
		if db.truncated {
			res.Truncated = true
		}
		if db.limitHit != "" && res.LimitHit == "" {
			res.LimitHit = db.limitHit
		}
	}
	if err != nil {
		finalize()
		return res, err
	}
	res.WALPresent = db.wal

	var master []sqliteRow
	if err := db.walkTable(1, -1, 0, 0, func(row sqliteRow) (bool, error) {
		master = append(master, row)
		return false, nil
	}); err != nil {
		finalize()
		if isSQLiteContextErr(err) {
			return res, err
		}
		return res, fmt.Errorf("%w: sqlite_master: %v", ErrOpenCodeSQLiteSchema, err)
	}

	type table struct {
		root int
		cols []string
	}
	tables := map[string]table{}
	timeIndexes := map[string]int{}
	var names []string
	for _, row := range master {
		if len(row.cols) < 5 {
			continue
		}
		switch row.cols[0].str() {
		case "table":
			name := row.cols[1].str()
			root, _ := row.cols[3].asInt()
			tables[name] = table{root: int(root), cols: sqliteColumnNames(row.cols[4].str())}
			names = append(names, name)
		case "index":
			tbl := row.cols[2].str()
			root, _ := row.cols[3].asInt()
			if root > 0 && sqliteIndexLeadsWithAscCol(row.cols[4].str(), "time_created") {
				if _, exists := timeIndexes[tbl]; !exists {
					timeIndexes[tbl] = int(root)
				}
			}
		}
	}
	sort.Strings(names)
	res.SchemaVersion = fmt.Sprintf("user_version=%d tables=%s", db.userVersion, strings.Join(names, ","))
	idx := func(t table, col string) int {
		for i, c := range t.cols {
			if c == col {
				return i
			}
		}
		return -1
	}
	msgT, partT := tables["message"], tables["part"]
	need := func(tn string, t table, cols ...string) ([]int, error) {
		out := make([]int, len(cols))
		for i, c := range cols {
			if out[i] = idx(t, c); out[i] < 0 {
				return nil, fmt.Errorf("%w: table %q lacks column %q (%s)", ErrOpenCodeSQLiteSchema, tn, c, res.SchemaVersion)
			}
		}
		return out, nil
	}
	mi, err := need("message", msgT, "id", "session_id", "time_created", "data")
	if err != nil {
		finalize()
		return res, err
	}
	pi, err := need("part", partT, "id", "message_id", "session_id", "time_created", "data")
	if err != nil {
		finalize()
		return res, err
	}

	sessions := map[string]bool{}
	examined := 0
	unknown := func(reason string) {
		res.Unknown++
		if res.UnknownReasons == nil {
			res.UnknownReasons = map[string]int{}
		}
		res.UnknownReasons[reason]++
	}
	admit := func(sid string, created int64) (ok bool, stop bool) {
		if (lim.SinceMillis > 0 && created < lim.SinceMillis) || (lim.UntilMillis > 0 && created >= lim.UntilMillis) {
			return false, false
		}
		if lim.MaxRecords > 0 && examined >= lim.MaxRecords {
			res.LimitHit = "max_records"
			return false, true
		}
		examined++
		if !sessions[sid] {
			if lim.MaxSessions > 0 && len(sessions) >= lim.MaxSessions {
				res.LimitHit = "max_sessions"
				return false, false
			}
			sessions[sid] = true
			res.Sessions = append(res.Sessions, sid)
		}
		return true, false
	}

	scanTable := func(tblName string, root, timeCol int, fn func(sqliteRow) (bool, error)) error {
		if (lim.SinceMillis > 0 || lim.UntilMillis > 0) && timeIndexes[tblName] > 0 {
			rowIDs, err := db.scanTimeIndexRange(timeIndexes[tblName], lim.SinceMillis, lim.UntilMillis)
			if err != nil {
				return err
			}
			sort.Slice(rowIDs, func(i, j int) bool { return rowIDs[i] < rowIDs[j] })
			for i, rid := range rowIDs {
				if i > 0 && rowIDs[i-1] == rid {
					continue
				}
				row, found, err := db.lookupTableRowID(root, rid)
				if err != nil {
					return err
				}
				if !found {
					continue
				}
				stop, err := fn(row)
				if err != nil {
					return err
				}
				if stop {
					return nil
				}
			}
			return nil
		}
		return db.walkTable(root, timeCol, lim.SinceMillis, lim.UntilMillis, fn)
	}

	err = scanTable("message", msgT.root, mi[2], func(row sqliteRow) (bool, error) {
		sid, created := row.col(mi[1]).str(), row.col(mi[2]).int()
		ok, stop := admit(sid, created)
		if stop {
			return true, nil
		}
		if !ok {
			return false, nil
		}
		var m struct {
			Role    string `json:"role"`
			ModelID string `json:"modelID"`
			Model   struct {
				ModelID string `json:"modelID"`
			} `json:"model"`
			Tokens *struct {
				Input     *int64 `json:"input"`
				Output    *int64 `json:"output"`
				Reasoning *int64 `json:"reasoning"`
				Cache     *struct {
					Read  *int64 `json:"read"`
					Write *int64 `json:"write"`
				} `json:"cache"`
			} `json:"tokens"`
		}
		if err := json.Unmarshal([]byte(row.col(mi[3]).str()), &m); err != nil {
			unknown("message_data_not_json")
			return false, nil
		}
		if m.Role != "assistant" {
			res.Parsed++
			return false, nil
		}
		u := OpenCodeUsage{SessionID: sid, MessageID: row.col(mi[0]).str(), Model: m.ModelID, Source: "missing"}
		if u.Model == "" {
			u.Model = m.Model.ModelID
		}
		if t := m.Tokens; t != nil && t.Input != nil && t.Output != nil {
			tok := AuditTokens{InputTokens: *t.Input, OutputTokens: *t.Output}
			if t.Cache != nil {
				if t.Cache.Read != nil {
					tok.CacheReadTokens = *t.Cache.Read
				}
				if t.Cache.Write != nil {
					tok.CacheCreateTokens = *t.Cache.Write
				}
			}
			u.Tokens, u.Reasoning, u.Exact, u.Source = &tok, t.Reasoning, true, "message.data.tokens"
		}
		res.Usage = append(res.Usage, u)
		res.Parsed++
		return false, nil
	})
	if err != nil {
		if isSQLiteContextErr(err) {
			finalize()
			return res, err
		}
		res.Truncated = true
		unknown("message_table_unreadable")
	}

	if res.LimitHit != "max_records" {
		err = scanTable("part", partT.root, pi[3], func(row sqliteRow) (bool, error) {
			sid, created := row.col(pi[2]).str(), row.col(pi[3]).int()
			ok, stop := admit(sid, created)
			if stop {
				return true, nil
			}
			if !ok {
				return false, nil
			}
			var p struct {
				Type   string `json:"type"`
				CallID string `json:"callID"`
				Tool   string `json:"tool"`
				State  struct {
					Status string `json:"status"`
				} `json:"state"`
			}
			if err := json.Unmarshal([]byte(row.col(pi[4]).str()), &p); err != nil {
				unknown("part_data_not_json")
				return false, nil
			}
			switch p.Type {
			case "tool":
				res.Tools = append(res.Tools, OpenCodeToolOutcome{
					SessionID: sid, MessageID: row.col(pi[1]).str(), PartID: row.col(pi[0]).str(),
					CallID: p.CallID, Tool: p.Tool, Status: p.State.Status, Failed: p.State.Status == "error",
				})
				res.Parsed++
			case "text", "reasoning", "step-start", "step-finish", "patch", "file", "snapshot", "agent", "compaction", "subtask", "retry":
				res.Parsed++
			default:
				unknown("part_type_" + p.Type)
			}
			return false, nil
		})
		if err != nil {
			if isSQLiteContextErr(err) {
				finalize()
				return res, err
			}
			res.Truncated = true
			unknown("part_table_unreadable")
		}
	}

	finalize()
	return res, nil
}

func isSQLiteContextErr(err error) bool {
	return errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded)
}

const sqlitePageCacheCap = 256

type sqliteReader struct {
	ctx         context.Context
	r           io.ReaderAt
	fileSize    int64
	maxBytes    int64
	bytesRead   int64
	truncated   bool
	limitHit    string
	hash        hash.Hash
	pageSize    int
	usable      int
	userVersion uint32
	wal         bool
	cache       map[int][]byte
	cacheOrder  []int
}

type sqliteValue struct {
	kind byte
	i    int64
	f    float64
	s    string
}

func (v sqliteValue) str() string { return v.s }
func (v sqliteValue) int() int64  { i, _ := v.asInt(); return i }
func (v sqliteValue) asInt() (int64, bool) {
	switch v.kind {
	case 'i':
		return v.i, true
	case 'f':
		return int64(v.f), true
	}
	return 0, false
}

type sqliteRow struct {
	rowid int64
	cols  []sqliteValue
}

func (r sqliteRow) col(i int) sqliteValue {
	if i < 0 || i >= len(r.cols) {
		return sqliteValue{kind: 'n'}
	}
	return r.cols[i]
}

func openSQLiteReader(ctx context.Context, r io.ReaderAt, fileSize, maxBytes int64) (*sqliteReader, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	db := &sqliteReader{
		ctx:      ctx,
		r:        r,
		fileSize: fileSize,
		maxBytes: maxBytes,
		hash:     sha256.New(),
		cache:    make(map[int][]byte, 32),
	}
	readPrefix := func(n int64) {
		if n <= 0 {
			return
		}
		buf := make([]byte, n)
		nr, _ := r.ReadAt(buf, 0)
		if nr > 0 {
			db.bytesRead += int64(nr)
			db.hash.Write(buf[:nr])
		}
	}
	if fileSize < 100 {
		n := fileSize
		if maxBytes > 0 && n > maxBytes {
			n = maxBytes
			db.truncated = true
			db.limitHit = "max_bytes"
		}
		readPrefix(n)
		return db, fmt.Errorf("%w: not a SQLite database", ErrOpenCodeSQLiteSchema)
	}
	if maxBytes > 0 && maxBytes < 100 {
		db.truncated = true
		db.limitHit = "max_bytes"
		readPrefix(maxBytes)
		return db, fmt.Errorf("%w: header exceeds max_bytes %d", ErrOpenCodeSQLiteSchema, maxBytes)
	}
	var hdr [100]byte
	nr, err := r.ReadAt(hdr[:], 0)
	if err != nil && !(err == io.EOF && nr == 100) {
		if nr > 0 {
			db.bytesRead += int64(nr)
			db.hash.Write(hdr[:nr])
		}
		db.truncated = true
		return db, fmt.Errorf("%w: header read: %v", ErrOpenCodeSQLiteSchema, err)
	}
	if string(hdr[:16]) != "SQLite format 3\x00" {
		db.bytesRead += int64(nr)
		db.hash.Write(hdr[:nr])
		return db, fmt.Errorf("%w: not a SQLite database", ErrOpenCodeSQLiteSchema)
	}
	ps := int(binary.BigEndian.Uint16(hdr[16:18]))
	if ps == 1 {
		ps = 65536
	}
	usable := ps - int(hdr[20])
	if ps < 512 || ps&(ps-1) != 0 || usable < 480 {
		db.bytesRead += int64(nr)
		db.hash.Write(hdr[:nr])
		return db, fmt.Errorf("%w: bad page size %d", ErrOpenCodeSQLiteSchema, ps)
	}
	if enc := binary.BigEndian.Uint32(hdr[56:60]); enc != 1 {
		db.bytesRead += int64(nr)
		db.hash.Write(hdr[:nr])
		return db, fmt.Errorf("%w: text encoding %d (only UTF-8)", ErrOpenCodeSQLiteSchema, enc)
	}
	if maxBytes > 0 && maxBytes < int64(ps) {
		db.truncated = true
		db.limitHit = "max_bytes"
		readPrefix(maxBytes)
		return db, fmt.Errorf("%w: page 1 exceeds max_bytes %d", ErrOpenCodeSQLiteSchema, maxBytes)
	}
	db.pageSize = ps
	db.usable = usable
	db.userVersion = binary.BigEndian.Uint32(hdr[60:64])
	db.wal = hdr[18] == 2 || hdr[19] == 2
	return db, nil
}

func (db *sqliteReader) page(n int) ([]byte, error) {
	if err := db.ctx.Err(); err != nil {
		return nil, err
	}
	if n < 1 {
		return nil, errors.New("page number out of range")
	}
	if pg, ok := db.cache[n]; ok {
		return pg, nil
	}
	off := int64(n-1) * int64(db.pageSize)
	if off < 0 || off+int64(db.pageSize) > db.fileSize {
		db.truncated = true
		return nil, fmt.Errorf("page %d beyond file size (truncated)", n)
	}
	if db.maxBytes > 0 && db.bytesRead+int64(db.pageSize) > db.maxBytes {
		db.truncated = true
		db.limitHit = "max_bytes"
		return nil, fmt.Errorf("page %d beyond max_bytes %d (truncated)", n, db.maxBytes)
	}
	pg := make([]byte, db.pageSize)
	nr, err := db.r.ReadAt(pg, off)
	if nr > 0 {
		db.bytesRead += int64(nr)
		db.hash.Write(pg[:nr])
	}
	if err != nil && !(err == io.EOF && nr == db.pageSize) {
		db.truncated = true
		return nil, fmt.Errorf("read page %d: %w", n, err)
	}
	if len(db.cacheOrder) >= sqlitePageCacheCap {
		evict := db.cacheOrder[0]
		delete(db.cache, evict)
		db.cacheOrder = db.cacheOrder[1:]
	}
	db.cache[n] = pg
	db.cacheOrder = append(db.cacheOrder, n)
	return pg, nil
}

func (db *sqliteReader) walkTable(root, timeCol int, sinceMillis, untilMillis int64, fn func(sqliteRow) (bool, error)) error {
	err := db.walkTablePage(root, 0, timeCol, sinceMillis, untilMillis, fn)
	if errors.Is(err, errSQLiteStopWalk) {
		return nil
	}
	return err
}

func (db *sqliteReader) walkTablePage(pn, depth, timeCol int, sinceMillis, untilMillis int64, fn func(sqliteRow) (bool, error)) error {
	if depth > 40 {
		return errors.New("b-tree too deep")
	}
	pg, err := db.page(pn)
	if err != nil {
		return err
	}
	hdr := 0
	if pn == 1 {
		hdr = 100
	}
	kind := pg[hdr]
	n := int(binary.BigEndian.Uint16(pg[hdr+3 : hdr+5]))
	switch kind {
	case 0x0d:
		filterTime := timeCol >= 0 && (sinceMillis > 0 || untilMillis > 0)
		for i := 0; i < n; i++ {
			p := hdr + 8 + 2*i
			if p+2 > len(pg) {
				return errors.New("cell pointer outside page")
			}
			off := int(binary.BigEndian.Uint16(pg[p : p+2]))
			if filterTime {
				if val, ok := sqliteLeafCellPrefixInt(pg, off, db.usable, timeCol); ok {
					if (sinceMillis > 0 && val < sinceMillis) || (untilMillis > 0 && val >= untilMillis) {
						continue
					}
				}
			}
			row, err := db.leafCell(pg, off)
			if err != nil {
				return err
			}
			stop, err := fn(row)
			if err != nil {
				return err
			}
			if stop {
				return errSQLiteStopWalk
			}
		}
	case 0x05:
		for i := 0; i < n; i++ {
			p := hdr + 12 + 2*i
			if p+2 > len(pg) {
				return errors.New("interior cell pointer outside page")
			}
			off := int(binary.BigEndian.Uint16(pg[p : p+2]))
			if off+4 > len(pg) {
				return errors.New("interior cell outside page")
			}
			if err := db.walkTablePage(int(binary.BigEndian.Uint32(pg[off:off+4])), depth+1, timeCol, sinceMillis, untilMillis, fn); err != nil {
				return err
			}
		}
		return db.walkTablePage(int(binary.BigEndian.Uint32(pg[hdr+8:hdr+12])), depth+1, timeCol, sinceMillis, untilMillis, fn)
	default:
		return fmt.Errorf("page %d: unexpected b-tree page type 0x%02x", pn, kind)
	}
	return nil
}

func (db *sqliteReader) lookupTableRowID(root int, target int64) (sqliteRow, bool, error) {
	pn := root
	for depth := 0; depth <= 40; depth++ {
		pg, err := db.page(pn)
		if err != nil {
			return sqliteRow{}, false, err
		}
		hdr := 0
		if pn == 1 {
			hdr = 100
		}
		kind := pg[hdr]
		n := int(binary.BigEndian.Uint16(pg[hdr+3 : hdr+5]))
		switch kind {
		case 0x05:
			var parseErr error
			idx := sort.Search(n, func(i int) bool {
				p := hdr + 12 + 2*i
				if p+2 > len(pg) {
					parseErr = errors.New("interior cell pointer outside page")
					return true
				}
				off := int(binary.BigEndian.Uint16(pg[p : p+2]))
				if off+4 >= len(pg) {
					parseErr = errors.New("interior cell outside page")
					return true
				}
				key, nk := sqliteVarint(pg[off+4:])
				if nk == 0 {
					parseErr = errors.New("bad interior cell varint")
					return true
				}
				return key >= target
			})
			if parseErr != nil {
				return sqliteRow{}, false, parseErr
			}
			if idx < n {
				p := hdr + 12 + 2*idx
				off := int(binary.BigEndian.Uint16(pg[p : p+2]))
				pn = int(binary.BigEndian.Uint32(pg[off : off+4]))
			} else {
				pn = int(binary.BigEndian.Uint32(pg[hdr+8 : hdr+12]))
			}
		case 0x0d:
			var parseErr error
			idx := sort.Search(n, func(i int) bool {
				p := hdr + 8 + 2*i
				if p+2 > len(pg) {
					parseErr = errors.New("cell pointer outside page")
					return true
				}
				off := int(binary.BigEndian.Uint16(pg[p : p+2]))
				if off >= len(pg) {
					parseErr = errors.New("cell offset outside page")
					return true
				}
				_, n1 := sqliteVarint(pg[off:])
				rowid, n2 := sqliteVarint(pg[off+n1:])
				if n1 == 0 || n2 == 0 {
					parseErr = errors.New("bad cell varint")
					return true
				}
				return rowid >= target
			})
			if parseErr != nil {
				return sqliteRow{}, false, parseErr
			}
			if idx >= n {
				return sqliteRow{}, false, nil
			}
			p := hdr + 8 + 2*idx
			off := int(binary.BigEndian.Uint16(pg[p : p+2]))
			_, n1 := sqliteVarint(pg[off:])
			rowid, _ := sqliteVarint(pg[off+n1:])
			if rowid != target {
				return sqliteRow{}, false, nil
			}
			row, err := db.leafCell(pg, off)
			return row, err == nil, err
		default:
			return sqliteRow{}, false, fmt.Errorf("page %d: unexpected table b-tree page type 0x%02x", pn, kind)
		}
	}
	return sqliteRow{}, false, errors.New("b-tree too deep")
}

func (db *sqliteReader) scanTimeIndexRange(root int, sinceMillis, untilMillis int64) ([]int64, error) {
	var rowIDs []int64
	err := db.walkIndexPage(root, 0, sinceMillis, untilMillis, &rowIDs)
	return rowIDs, err
}

func sqliteIndexKeyBounds(v sqliteValue, sinceMillis, untilMillis int64) (belowSince, atOrAboveUntil bool) {
	switch v.kind {
	case 'n':
		return sinceMillis > 0, false
	case 'i', 'f':
		iv := v.int()
		return sinceMillis > 0 && iv < sinceMillis, untilMillis > 0 && iv >= untilMillis
	default:
		return false, untilMillis > 0
	}
}

func (db *sqliteReader) walkIndexPage(pn, depth int, sinceMillis, untilMillis int64, out *[]int64) error {
	if depth > 40 {
		return errors.New("index b-tree too deep")
	}
	pg, err := db.page(pn)
	if err != nil {
		return err
	}
	hdr := 0
	if pn == 1 {
		hdr = 100
	}
	kind := pg[hdr]
	n := int(binary.BigEndian.Uint16(pg[hdr+3 : hdr+5]))
	switch kind {
	case 0x0a:
		start := 0
		if sinceMillis > 0 && n > 0 {
			var parseErr error
			start = sort.Search(n, func(i int) bool {
				p := hdr + 8 + 2*i
				if p+2 > len(pg) {
					parseErr = errors.New("index cell pointer outside page")
					return true
				}
				off := int(binary.BigEndian.Uint16(pg[p : p+2]))
				cols, err := db.indexCell(pg, off, false)
				if err != nil {
					parseErr = err
					return true
				}
				if len(cols) == 0 {
					return false
				}
				below, _ := sqliteIndexKeyBounds(cols[0], sinceMillis, untilMillis)
				return !below
			})
			if parseErr != nil {
				return parseErr
			}
		}
		for i := start; i < n; i++ {
			p := hdr + 8 + 2*i
			if p+2 > len(pg) {
				return errors.New("index cell pointer outside page")
			}
			off := int(binary.BigEndian.Uint16(pg[p : p+2]))
			cols, err := db.indexCell(pg, off, false)
			if err != nil {
				return err
			}
			if len(cols) < 2 {
				continue
			}
			below, atOrAbove := sqliteIndexKeyBounds(cols[0], sinceMillis, untilMillis)
			if atOrAbove {
				return nil
			}
			if !below {
				if rid, ok := cols[len(cols)-1].asInt(); ok {
					*out = append(*out, rid)
				}
			}
		}
	case 0x02:
		for i := 0; i < n; i++ {
			p := hdr + 12 + 2*i
			if p+2 > len(pg) {
				return errors.New("interior index cell pointer outside page")
			}
			off := int(binary.BigEndian.Uint16(pg[p : p+2]))
			if off+4 > len(pg) {
				return errors.New("interior index cell outside page")
			}
			leftChild := int(binary.BigEndian.Uint32(pg[off : off+4]))
			cols, err := db.indexCell(pg, off+4, true)
			if err != nil {
				return err
			}
			if len(cols) < 2 {
				continue
			}
			below, atOrAbove := sqliteIndexKeyBounds(cols[0], sinceMillis, untilMillis)
			if !below {
				if err := db.walkIndexPage(leftChild, depth+1, sinceMillis, untilMillis, out); err != nil {
					return err
				}
			}
			if atOrAbove {
				return nil
			}
			if !below {
				if rid, ok := cols[len(cols)-1].asInt(); ok {
					*out = append(*out, rid)
				}
			}
		}
		rightChild := int(binary.BigEndian.Uint32(pg[hdr+8 : hdr+12]))
		return db.walkIndexPage(rightChild, depth+1, sinceMillis, untilMillis, out)
	default:
		return fmt.Errorf("page %d: unexpected index b-tree page type 0x%02x", pn, kind)
	}
	return nil
}

func (db *sqliteReader) indexCell(pg []byte, off int, _ bool) ([]sqliteValue, error) {
	if off >= len(pg) {
		return nil, errors.New("index cell offset outside page")
	}
	size, n1 := sqliteVarint(pg[off:])
	if n1 == 0 || size < 0 {
		return nil, errors.New("bad index cell varint")
	}
	payload, err := db.readPayload(pg, off+n1, size, true)
	if err != nil {
		return nil, err
	}
	return sqliteDecodeRecord(payload)
}

func sqliteLocalPayloadSize(size int64, usable int, isIndex bool) int {
	x := usable - 35
	if isIndex {
		x = (usable-12)*64/255 - 23
	}
	if int(size) <= x {
		return int(size)
	}
	m := (usable-12)*32/255 - 23
	k := m + (int(size)-m)%(usable-4)
	if k <= x {
		return k
	}
	return m
}

func (db *sqliteReader) readPayload(pg []byte, start int, size int64, isIndex bool) ([]byte, error) {
	u := db.usable
	local := sqliteLocalPayloadSize(size, u, isIndex)
	if start+local > len(pg) {
		return nil, errors.New("cell payload outside page")
	}
	payload := append([]byte(nil), pg[start:start+local]...)
	if local < int(size) {
		if start+local+4 > len(pg) {
			return nil, errors.New("overflow pointer outside page")
		}
		next := int(binary.BigEndian.Uint32(pg[start+local:]))
		for len(payload) < int(size) {
			if next == 0 {
				return nil, errors.New("overflow chain ended early")
			}
			op, err := db.page(next)
			if err != nil {
				return nil, err
			}
			next = int(binary.BigEndian.Uint32(op[:4]))
			take := int(size) - len(payload)
			if take > u-4 {
				take = u - 4
			}
			payload = append(payload, op[4:4+take]...)
		}
	}
	return payload, nil
}

func sqliteVarint(b []byte) (int64, int) {
	var v uint64
	for i := 0; i < 9 && i < len(b); i++ {
		if i == 8 {
			return int64(v<<8 | uint64(b[i])), 9
		}
		v = v<<7 | uint64(b[i]&0x7f)
		if b[i]&0x80 == 0 {
			return int64(v), i + 1
		}
	}
	return 0, 0
}

func sqliteSerialSize(t int64) (int, bool) {
	switch {
	case t == 0, t == 8, t == 9:
		return 0, true
	case t >= 1 && t <= 4:
		return int(t), true
	case t == 5:
		return 6, true
	case t == 6, t == 7:
		return 8, true
	case t >= 12:
		if t%2 == 1 {
			return int((t - 13) / 2), true
		}
		return int((t - 12) / 2), true
	default:
		return 0, false
	}
}

func sqliteLeafCellPrefixInt(pg []byte, off, usable, colIdx int) (int64, bool) {
	if off >= len(pg) {
		return 0, false
	}
	size, n1 := sqliteVarint(pg[off:])
	_, n2 := sqliteVarint(pg[off+n1:])
	if n1 == 0 || n2 == 0 || size < 0 {
		return 0, false
	}
	start := off + n1 + n2
	local := sqliteLocalPayloadSize(size, usable, false)
	if start+local > len(pg) {
		return 0, false
	}
	p := pg[start : start+local]
	hlen, n := sqliteVarint(p)
	if n == 0 || int(hlen) > len(p) {
		return 0, false
	}
	bodyOff := int(hlen)
	col := 0
	for pos := n; pos < int(hlen); {
		t, k := sqliteVarint(p[pos:])
		if k == 0 {
			return 0, false
		}
		sz, ok := sqliteSerialSize(t)
		if !ok {
			return 0, false
		}
		if col == colIdx {
			if bodyOff+sz > len(p) {
				return 0, false
			}
			b := p[bodyOff : bodyOff+sz]
			switch {
			case t == 8:
				return 0, true
			case t == 9:
				return 1, true
			case t >= 1 && t <= 6:
				v := int64(int8(b[0]))
				for _, c := range b[1:] {
					v = v<<8 | int64(c)
				}
				return v, true
			case t == 7:
				return int64(math.Float64frombits(binary.BigEndian.Uint64(b))), true
			default:
				return 0, false
			}
		}
		bodyOff += sz
		col++
		pos += k
	}
	return 0, false
}

func (db *sqliteReader) leafCell(pg []byte, off int) (sqliteRow, error) {
	if off >= len(pg) {
		return sqliteRow{}, errors.New("cell offset outside page")
	}
	size, n1 := sqliteVarint(pg[off:])
	rowid, n2 := sqliteVarint(pg[off+n1:])
	if n1 == 0 || n2 == 0 || size < 0 {
		return sqliteRow{}, errors.New("bad cell varint")
	}
	payload, err := db.readPayload(pg, off+n1+n2, size, false)
	if err != nil {
		return sqliteRow{}, err
	}
	cols, err := sqliteDecodeRecord(payload)
	return sqliteRow{rowid: rowid, cols: cols}, err
}

func sqliteDecodeRecord(p []byte) ([]sqliteValue, error) {
	hlen, n := sqliteVarint(p)
	if n == 0 || int(hlen) > len(p) {
		return nil, errors.New("bad record header")
	}
	var types []int64
	for pos := n; pos < int(hlen); {
		t, k := sqliteVarint(p[pos:])
		if k == 0 {
			return nil, errors.New("bad serial type")
		}
		types = append(types, t)
		pos += k
	}
	body := p[hlen:]
	var out []sqliteValue
	take := func(k int) ([]byte, error) {
		if k > len(body) {
			return nil, errors.New("record body short")
		}
		b := body[:k]
		body = body[k:]
		return b, nil
	}
	for _, t := range types {
		switch {
		case t == 0:
			out = append(out, sqliteValue{kind: 'n'})
		case t >= 1 && t <= 6, t == 8, t == 9:
			sz := map[int64]int{1: 1, 2: 2, 3: 3, 4: 4, 5: 6, 6: 8, 8: 0, 9: 0}[t]
			b, err := take(sz)
			if err != nil {
				return nil, err
			}
			var v int64
			if t == 9 {
				v = 1
			}
			if sz > 0 {
				v = int64(int8(b[0]))
				for _, c := range b[1:] {
					v = v<<8 | int64(c)
				}
			}
			out = append(out, sqliteValue{kind: 'i', i: v})
		case t == 7:
			b, err := take(8)
			if err != nil {
				return nil, err
			}
			out = append(out, sqliteValue{kind: 'f', f: math.Float64frombits(binary.BigEndian.Uint64(b))})
		case t >= 12:
			k := int((t - 12) / 2)
			if t%2 == 1 {
				k = int((t - 13) / 2)
			}
			b, err := take(k)
			if err != nil {
				return nil, err
			}
			kind := byte('b')
			if t%2 == 1 {
				kind = 't'
			}
			out = append(out, sqliteValue{kind: kind, s: string(b)})
		default:
			return nil, fmt.Errorf("reserved serial type %d", t)
		}
	}
	return out, nil
}

func sqliteColumnNames(ddl string) []string {
	open, end := strings.Index(ddl, "("), strings.LastIndex(ddl, ")")
	if open < 0 || end <= open {
		return nil
	}
	var defs []string
	depth, last := 0, open+1
	for i := open + 1; i < end; i++ {
		switch ddl[i] {
		case '(':
			depth++
		case ')':
			depth--
		case ',':
			if depth == 0 {
				defs = append(defs, ddl[last:i])
				last = i + 1
			}
		}
	}
	defs = append(defs, ddl[last:end])
	var cols []string
	for _, d := range defs {
		f := strings.Fields(d)
		if len(f) == 0 {
			continue
		}
		switch strings.ToUpper(f[0]) {
		case "PRIMARY", "FOREIGN", "UNIQUE", "CHECK", "CONSTRAINT":
			continue
		}
		cols = append(cols, strings.Trim(f[0], "`\"[]'"))
	}
	return cols
}

func sqliteIndexLeadsWithAscCol(ddl, want string) bool {
	open := strings.Index(ddl, "(")
	if open < 0 {
		return false
	}
	depth, end := 0, -1
	for i := open; i < len(ddl); i++ {
		switch ddl[i] {
		case '(':
			depth++
		case ')':
			depth--
			if depth == 0 {
				end = i
			}
		}
		if end >= 0 {
			break
		}
	}
	if end <= open {
		return false
	}
	if strings.Contains(strings.ToUpper(ddl[end+1:]), "WHERE") {
		return false
	}
	first := ddl[open+1 : end]
	if comma := strings.IndexByte(first, ','); comma >= 0 {
		first = first[:comma]
	}
	if strings.ContainsAny(first, "()") {
		return false
	}
	fields := strings.Fields(first)
	if len(fields) == 0 {
		return false
	}
	col := strings.Trim(fields[0], "`\"[]'")
	if !strings.EqualFold(col, want) {
		return false
	}
	for _, tok := range fields[1:] {
		if strings.EqualFold(tok, "DESC") {
			return false
		}
	}
	return true
}
