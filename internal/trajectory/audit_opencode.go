package trajectory

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"sort"
	"strings"
)

// OpenCode SQLite snapshot reader (reader leaf of #12153).
//
// The module carries no SQLite driver, so this is a minimal pure-Go reader of
// the on-disk format: it opens the file read-only, reads at most MaxBytes,
// walks table b-trees, and never writes, locks, or replays a -wal sidecar.
// Production audit dispatch is a separate leaf; nothing here is wired into
// RunAudit.

// OpenCodeSQLiteLimits bounds one snapshot read. Zero values mean "default"
// for MaxBytes and "unbounded" for the others.
type OpenCodeSQLiteLimits struct {
	MaxBytes    int64 // bytes of the file read and digested (default 64 MiB)
	MaxSessions int   // distinct sessions admitted (0 = unlimited)
	MaxRecords  int   // message+part rows examined (0 = unlimited)
	SinceMillis int64 // inclusive lower bound on row time_created (0 = none)
	UntilMillis int64 // exclusive upper bound on row time_created (0 = none)
}

const openCodeSQLiteDefaultMaxBytes = 64 << 20

// OpenCodeUsage is one assistant message's token usage. Tokens is nil when the
// message carried no usage (never an invented zero).
type OpenCodeUsage struct {
	SessionID string       `json:"session_id"`
	MessageID string       `json:"message_id"`
	Model     string       `json:"model,omitempty"`
	Tokens    *AuditTokens `json:"tokens,omitempty"`
	Reasoning *int64       `json:"reasoning_tokens,omitempty"`
	Exact     bool         `json:"exact"`
	Source    string       `json:"source"` // "message.data.tokens" or "missing"
}

// OpenCodeToolOutcome is one tool part. Failed is true only for status "error".
// Status is preserved verbatim, so "running"/unknown states stay visible.
type OpenCodeToolOutcome struct {
	SessionID string `json:"session_id"`
	MessageID string `json:"message_id"`
	PartID    string `json:"part_id"`
	CallID    string `json:"call_id"`
	Tool      string `json:"tool"`
	Status    string `json:"status"`
	Failed    bool   `json:"failed"`
}

// OpenCodeSQLiteResult is the parsed snapshot. Every examined row is counted
// in exactly one of Parsed or Unknown.
type OpenCodeSQLiteResult struct {
	SourceSHA256   string                `json:"source_sha256"` // digest of the bytes read
	BytesRead      int64                 `json:"bytes_read"`
	FileBytes      int64                 `json:"file_bytes"`
	Truncated      bool                  `json:"truncated"` // file exceeded MaxBytes or a page lay beyond the read
	LimitHit       string                `json:"limit_hit,omitempty"`
	SchemaVersion  string                `json:"schema_version"` // "user_version=N tables=a,b,c"
	WALPresent     bool                  `json:"wal_mode"`       // header says WAL: the -wal sidecar is NOT read
	Sessions       []string              `json:"sessions"`
	Usage          []OpenCodeUsage       `json:"usage"`
	Tools          []OpenCodeToolOutcome `json:"tools"`
	Parsed         int                   `json:"parsed_records"`
	Unknown        int                   `json:"unknown_records"`
	UnknownReasons map[string]int        `json:"unknown_reasons,omitempty"`
}

// ErrOpenCodeSQLiteSchema is returned (wrapped) when the file is not a SQLite
// database or lacks the message/part tables with the columns this reader needs.
var ErrOpenCodeSQLiteSchema = errors.New("opencode sqlite: unsupported schema")

// ReadOpenCodeSQLite parses a bounded read-only snapshot at path.
func ReadOpenCodeSQLite(path string, lim OpenCodeSQLiteLimits) (OpenCodeSQLiteResult, error) {
	var res OpenCodeSQLiteResult
	if lim.MaxBytes <= 0 {
		lim.MaxBytes = openCodeSQLiteDefaultMaxBytes
	}
	f, err := os.OpenFile(path, os.O_RDONLY, 0)
	if err != nil {
		return res, err
	}
	defer f.Close()
	st, err := f.Stat()
	if err != nil {
		return res, err
	}
	res.FileBytes = st.Size()
	data, err := io.ReadAll(io.LimitReader(f, lim.MaxBytes))
	if err != nil {
		return res, err
	}
	res.BytesRead = int64(len(data))
	sum := sha256.Sum256(data)
	res.SourceSHA256 = hex.EncodeToString(sum[:])
	res.Truncated = res.FileBytes > res.BytesRead

	db, err := openSQLiteImage(data)
	if err != nil {
		return res, err
	}
	res.WALPresent = db.wal
	master, err := db.scan(1)
	if err != nil {
		return res, fmt.Errorf("%w: sqlite_master: %v", ErrOpenCodeSQLiteSchema, err)
	}
	type table struct {
		root int
		cols []string
	}
	tables := map[string]table{}
	var names []string
	for _, row := range master {
		if len(row.cols) < 5 || row.cols[0].str() != "table" {
			continue
		}
		name := row.cols[1].str()
		root, _ := row.cols[3].asInt()
		tables[name] = table{root: int(root), cols: sqliteColumnNames(row.cols[4].str())}
		names = append(names, name)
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
		return res, err
	}
	pi, err := need("part", partT, "id", "message_id", "session_id", "time_created", "data")
	if err != nil {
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
		if lim.MaxRecords > 0 && examined >= lim.MaxRecords {
			res.LimitHit = "max_records"
			return false, true
		}
		examined++
		if (lim.SinceMillis > 0 && created < lim.SinceMillis) || (lim.UntilMillis > 0 && created >= lim.UntilMillis) {
			return false, false
		}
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

	msgs, err := db.scan(msgT.root)
	if err != nil {
		res.Truncated = true
		unknown("message_table_unreadable")
	}
	for _, row := range msgs {
		sid, created := row.col(mi[1]).str(), row.col(mi[2]).int()
		ok, stop := admit(sid, created)
		if stop {
			break
		}
		if !ok {
			continue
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
			continue
		}
		if m.Role != "assistant" {
			res.Parsed++
			continue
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
	}

	parts, err := db.scan(partT.root)
	if err != nil {
		res.Truncated = true
		unknown("part_table_unreadable")
	}
	for _, row := range parts {
		if res.LimitHit == "max_records" {
			break
		}
		sid, created := row.col(pi[2]).str(), row.col(pi[3]).int()
		ok, stop := admit(sid, created)
		if stop {
			break
		}
		if !ok {
			continue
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
			continue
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
	}
	return res, nil
}

// ---- minimal SQLite file-format reader (read-only, in-memory image) ----

type sqliteImage struct {
	b           []byte
	pageSize    int
	usable      int
	userVersion uint32
	wal         bool
}

type sqliteValue struct {
	kind byte // 'n' null, 'i' int, 'f' float, 't' text, 'b' blob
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

func openSQLiteImage(b []byte) (*sqliteImage, error) {
	if len(b) < 100 || string(b[:16]) != "SQLite format 3\x00" {
		return nil, fmt.Errorf("%w: not a SQLite database", ErrOpenCodeSQLiteSchema)
	}
	ps := int(binary.BigEndian.Uint16(b[16:18]))
	if ps == 1 {
		ps = 65536
	}
	if ps < 512 || ps&(ps-1) != 0 {
		return nil, fmt.Errorf("%w: bad page size %d", ErrOpenCodeSQLiteSchema, ps)
	}
	if enc := binary.BigEndian.Uint32(b[56:60]); enc != 1 {
		return nil, fmt.Errorf("%w: text encoding %d (only UTF-8)", ErrOpenCodeSQLiteSchema, enc)
	}
	return &sqliteImage{
		b: b, pageSize: ps, usable: ps - int(b[20]),
		userVersion: binary.BigEndian.Uint32(b[60:64]), wal: b[18] == 2 || b[19] == 2,
	}, nil
}

func (db *sqliteImage) page(n int) ([]byte, error) {
	if n < 1 {
		return nil, errors.New("page number out of range")
	}
	off := (n - 1) * db.pageSize
	if off+db.pageSize > len(db.b) {
		return nil, fmt.Errorf("page %d beyond bytes read (truncated)", n)
	}
	return db.b[off : off+db.pageSize], nil
}

// scan returns every row of the table b-tree rooted at page root, in rowid
// (source) order. Rows already collected are returned alongside any error.
func (db *sqliteImage) scan(root int) ([]sqliteRow, error) {
	var rows []sqliteRow
	err := db.walk(root, 0, &rows)
	return rows, err
}

func (db *sqliteImage) walk(pn, depth int, rows *[]sqliteRow) error {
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
		for i := 0; i < n; i++ {
			p := hdr + 8 + 2*i
			if p+2 > len(pg) {
				return errors.New("cell pointer outside page")
			}
			row, err := db.leafCell(pg, int(binary.BigEndian.Uint16(pg[p:p+2])))
			if err != nil {
				return err
			}
			*rows = append(*rows, row)
		}
	case 0x05:
		for i := 0; i < n; i++ {
			p := hdr + 12 + 2*i
			off := int(binary.BigEndian.Uint16(pg[p : p+2]))
			if off+4 > len(pg) {
				return errors.New("interior cell outside page")
			}
			if err := db.walk(int(binary.BigEndian.Uint32(pg[off:off+4])), depth+1, rows); err != nil {
				return err
			}
		}
		return db.walk(int(binary.BigEndian.Uint32(pg[hdr+8:hdr+12])), depth+1, rows)
	default:
		return fmt.Errorf("page %d: unexpected b-tree page type 0x%02x", pn, kind)
	}
	return nil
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

func (db *sqliteImage) leafCell(pg []byte, off int) (sqliteRow, error) {
	if off >= len(pg) {
		return sqliteRow{}, errors.New("cell offset outside page")
	}
	size, n1 := sqliteVarint(pg[off:])
	rowid, n2 := sqliteVarint(pg[off+n1:])
	if n1 == 0 || n2 == 0 || size < 0 {
		return sqliteRow{}, errors.New("bad cell varint")
	}
	start := off + n1 + n2
	u := db.usable
	x := u - 35
	local := int(size)
	if int(size) > x {
		m := (u-12)*32/255 - 23
		k := m + (int(size)-m)%(u-4)
		if k <= x {
			local = k
		} else {
			local = m
		}
	}
	if start+local > len(pg) {
		return sqliteRow{}, errors.New("cell payload outside page")
	}
	payload := append([]byte(nil), pg[start:start+local]...)
	if local < int(size) {
		if start+local+4 > len(pg) {
			return sqliteRow{}, errors.New("overflow pointer outside page")
		}
		next := int(binary.BigEndian.Uint32(pg[start+local:]))
		for len(payload) < int(size) {
			if next == 0 {
				return sqliteRow{}, errors.New("overflow chain ended early")
			}
			op, err := db.page(next)
			if err != nil {
				return sqliteRow{}, err
			}
			next = int(binary.BigEndian.Uint32(op[:4]))
			take := int(size) - len(payload)
			if take > u-4 {
				take = u - 4
			}
			payload = append(payload, op[4:4+take]...)
		}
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

// sqliteColumnNames extracts column names, in order, from a CREATE TABLE
// statement. Table constraints are skipped.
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
