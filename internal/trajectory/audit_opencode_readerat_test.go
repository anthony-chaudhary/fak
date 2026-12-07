package trajectory

import (
	"context"
	"encoding/binary"
	"io"
	"os"
	"path/filepath"
	"testing"
	"time"
)

type sparseSQLiteReaderAt struct {
	pageSize int
	fileSize int64
	pages    map[int][]byte
	reads    map[int]int
}

func (s *sparseSQLiteReaderAt) ReadAt(p []byte, off int64) (int, error) {
	if off < 0 || off >= s.fileSize {
		return 0, io.EOF
	}
	if off == 0 && len(p) == 100 { //boundarylint:ignore CHANGE_DETECTOR_TEST the mock SQLite header page is a fixed 100-byte read window
		pg := s.pages[1]
		n := copy(p, pg[:100])
		return n, nil
	}
	pn := int(off/int64(s.pageSize)) + 1
	if s.reads == nil {
		s.reads = map[int]int{}
	}
	s.reads[pn]++
	pg, ok := s.pages[pn]
	if !ok {
		pg = make([]byte, s.pageSize)
	}
	n := copy(p, pg)
	if n < len(p) {
		return n, io.ErrUnexpectedEOF
	}
	return n, nil
}

func testEncodeVarint(v uint64) []byte {
	var tmp [9]byte
	if v > 0x00ffffffffffffff {
		tmp[8] = byte(v)
		v >>= 8
		for i := 7; i >= 0; i-- {
			tmp[i] = byte(v&0x7f) | 0x80
			v >>= 7
		}
		return tmp[:]
	}
	i := 8
	tmp[i] = byte(v & 0x7f)
	v >>= 7
	for v > 0 {
		i--
		tmp[i] = byte(v&0x7f) | 0x80
		v >>= 7
	}
	return append([]byte(nil), tmp[i:]...)
}

func testEncodeRecord(vals ...any) []byte {
	var hdr, body []byte
	for _, v := range vals {
		switch x := v.(type) {
		case nil:
			hdr = append(hdr, 0)
		case int64:
			switch {
			case x == 0:
				hdr = append(hdr, 8)
			case x == 1:
				hdr = append(hdr, 9)
			case x >= -128 && x <= 127:
				hdr = append(hdr, 1)
				body = append(body, byte(x))
			case x >= -32768 && x <= 32767:
				hdr = append(hdr, 2)
				var b [2]byte
				binary.BigEndian.PutUint16(b[:], uint16(x))
				body = append(body, b[:]...)
			case x >= -2147483648 && x <= 2147483647:
				hdr = append(hdr, 4)
				var b [4]byte
				binary.BigEndian.PutUint32(b[:], uint32(x))
				body = append(body, b[:]...)
			default:
				hdr = append(hdr, 6)
				var b [8]byte
				binary.BigEndian.PutUint64(b[:], uint64(x))
				body = append(body, b[:]...)
			}
		case int:
			return testEncodeRecord(append([]any{}, vals...)...)
		case string:
			st := uint64(len(x)*2 + 13)
			hdr = append(hdr, testEncodeVarint(st)...)
			body = append(body, x...)
		}
	}
	hlen := uint64(len(hdr) + 1)
	if hlen >= 128 {
		hlen = uint64(len(hdr) + len(testEncodeVarint(uint64(len(hdr)+2))))
	}
	out := testEncodeVarint(hlen)
	out = append(out, hdr...)
	out = append(out, body...)
	return out
}

func testMakeSQLiteHeader(pg []byte, pageSize int) {
	copy(pg[:16], "SQLite format 3\x00")
	binary.BigEndian.PutUint16(pg[16:18], uint16(pageSize))
	pg[18] = 1
	pg[19] = 1
	pg[20] = 0
	pg[21] = 64
	pg[22] = 32
	pg[23] = 32
	binary.BigEndian.PutUint32(pg[56:60], 1)
}

type testTableCell struct {
	rowid    int64
	payload  []byte
	overflow int
}

func testBuildTableLeafPage(pageSize int, isPage1 bool, cells []testTableCell) []byte {
	pg := make([]byte, pageSize)
	hdr := 0
	if isPage1 {
		testMakeSQLiteHeader(pg, pageSize)
		hdr = 100
	}
	pg[hdr] = 0x0d
	binary.BigEndian.PutUint16(pg[hdr+3:hdr+5], uint16(len(cells)))
	cursor := pageSize
	for i, c := range cells {
		var raw []byte
		if c.overflow > 0 {
			u := pageSize
			x := u - 35
			m := (u-12)*32/255 - 23
			k := m + (len(c.payload)-m)%(u-4)
			local := m
			if k <= x {
				local = k
			}
			raw = append(raw, testEncodeVarint(uint64(len(c.payload)))...)
			raw = append(raw, testEncodeVarint(uint64(c.rowid))...)
			raw = append(raw, c.payload[:local]...)
			var ov [4]byte
			binary.BigEndian.PutUint32(ov[:], uint32(c.overflow))
			raw = append(raw, ov[:]...)
		} else {
			raw = append(raw, testEncodeVarint(uint64(len(c.payload)))...)
			raw = append(raw, testEncodeVarint(uint64(c.rowid))...)
			raw = append(raw, c.payload...)
		}
		cursor -= len(raw)
		copy(pg[cursor:], raw)
		binary.BigEndian.PutUint16(pg[hdr+8+2*i:hdr+10+2*i], uint16(cursor))
	}
	binary.BigEndian.PutUint16(pg[hdr+5:hdr+7], uint16(cursor))
	return pg
}

type testTableInteriorEntry struct {
	leftChild uint32
	keyRowID  int64
}

func testBuildTableInteriorPage(pageSize int, entries []testTableInteriorEntry, rightChild uint32) []byte {
	pg := make([]byte, pageSize)
	pg[0] = 0x05
	binary.BigEndian.PutUint16(pg[3:5], uint16(len(entries)))
	binary.BigEndian.PutUint32(pg[8:12], rightChild)
	cursor := pageSize
	for i, e := range entries {
		var raw [4]byte
		binary.BigEndian.PutUint32(raw[:], e.leftChild)
		cell := append(raw[:], testEncodeVarint(uint64(e.keyRowID))...)
		cursor -= len(cell)
		copy(pg[cursor:], cell)
		binary.BigEndian.PutUint16(pg[12+2*i:14+2*i], uint16(cursor))
	}
	binary.BigEndian.PutUint16(pg[5:7], uint16(cursor))
	return pg
}

func testBuildIndexLeafPage(pageSize int, payloads [][]byte) []byte {
	pg := make([]byte, pageSize)
	pg[0] = 0x0a
	binary.BigEndian.PutUint16(pg[3:5], uint16(len(payloads)))
	cursor := pageSize
	for i, pl := range payloads {
		cell := append(testEncodeVarint(uint64(len(pl))), pl...)
		cursor -= len(cell)
		copy(pg[cursor:], cell)
		binary.BigEndian.PutUint16(pg[8+2*i:10+2*i], uint16(cursor))
	}
	binary.BigEndian.PutUint16(pg[5:7], uint16(cursor))
	return pg
}

type testIndexInteriorEntry struct {
	leftChild uint32
	payload   []byte
}

func testBuildIndexInteriorPage(pageSize int, entries []testIndexInteriorEntry, rightChild uint32) []byte {
	pg := make([]byte, pageSize)
	pg[0] = 0x02
	binary.BigEndian.PutUint16(pg[3:5], uint16(len(entries)))
	binary.BigEndian.PutUint32(pg[8:12], rightChild)
	cursor := pageSize
	for i, e := range entries {
		var raw [4]byte
		binary.BigEndian.PutUint32(raw[:], e.leftChild)
		cell := append(raw[:], testEncodeVarint(uint64(len(e.payload)))...)
		cell = append(cell, e.payload...)
		cursor -= len(cell)
		copy(pg[cursor:], cell)
		binary.BigEndian.PutUint16(pg[12+2*i:14+2*i], uint16(cursor))
	}
	binary.BigEndian.PutUint16(pg[5:7], uint16(cursor))
	return pg
}

// fak-test:runtime fast est=20ms
func TestAuditOpenCodeReaderAtLargeLogicalDB(t *testing.T) {
	t.Parallel()
	const pageSize = 4096
	const msgPage = 200000
	const partPage = 200001
	const logicalSize = int64(partPage+10) * pageSize

	masterPage := testBuildTableLeafPage(pageSize, true, []testTableCell{
		{rowid: 1, payload: testEncodeRecord("table", "message", "message", int64(msgPage), "CREATE TABLE message(id text, session_id text, time_created integer, data text)")},
		{rowid: 2, payload: testEncodeRecord("table", "part", "part", int64(partPage), "CREATE TABLE part(id text, message_id text, session_id text, time_created integer, data text)")},
	})
	msgLeaf := testBuildTableLeafPage(pageSize, false, []testTableCell{
		{rowid: 1, payload: testEncodeRecord("m1", "s1", int64(1700000005000), `{"role":"assistant","modelID":"qwen3.8","tokens":{"input":42,"output":8,"cache":{"read":10,"write":2}}}`)},
	})
	partLeaf := testBuildTableLeafPage(pageSize, false, []testTableCell{
		{rowid: 1, payload: testEncodeRecord("p1", "m1", "s1", int64(1700000005000), `{"type":"tool","callID":"c1","tool":"bash","state":{"status":"completed"}}`)},
	})

	ra := &sparseSQLiteReaderAt{
		pageSize: pageSize,
		fileSize: logicalSize,
		pages: map[int][]byte{
			1:        masterPage,
			msgPage:  msgLeaf,
			partPage: partLeaf,
		},
	}

	res, err := ReadOpenCodeSQLiteReaderAt(context.Background(), ra, logicalSize, OpenCodeSQLiteLimits{})
	if err != nil {
		t.Fatalf("ReadOpenCodeSQLiteReaderAt: %v", err)
	}
	if res.Truncated || res.LimitHit != "" {
		t.Fatalf("unexpected truncation on >64MiB logical DB: %+v", res)
	}
	if res.FileBytes <= 64<<20 {
		t.Fatalf("expected >64MiB logical FileBytes, got %d", res.FileBytes)
	}
	if res.BytesRead != 3*pageSize {
		t.Fatalf("expected exactly 3 pages (%d bytes) read on demand, got %d", 3*pageSize, res.BytesRead)
	}
	if res.SourceSHA256 == "" || len(res.Usage) != 1 || len(res.Tools) != 1 || res.Parsed != 2 || res.Unknown != 0 {
		t.Fatalf("unexpected parsed result: %+v", res)
	}
	if res.Usage[0].Tokens == nil || *res.Usage[0].Tokens != (AuditTokens{InputTokens: 42, OutputTokens: 8, CacheReadTokens: 10, CacheCreateTokens: 2}) {
		t.Fatalf("unexpected tokens: %+v", res.Usage[0])
	}
}

// fak-test:runtime fast est=20ms
func TestAuditOpenCodeTimeIndexPushdown(t *testing.T) {
	t.Parallel()
	const pageSize = 4096
	const (
		msgRoot     = 10
		msgLeafOld  = 11
		msgLeafMid  = 12
		msgLeafNew  = 13
		partRoot    = 20
		msgIdxRoot  = 30
		msgIdxOld   = 31
		msgIdxMid   = 32
		msgIdxNew   = 33
		partIdxRoot = 40
	)
	const logicalSize = int64(50) * pageSize

	masterPage := testBuildTableLeafPage(pageSize, true, []testTableCell{
		{rowid: 1, payload: testEncodeRecord("table", "message", "message", int64(msgRoot), "CREATE TABLE message(id text, session_id text, time_created integer, data text)")},
		{rowid: 2, payload: testEncodeRecord("table", "part", "part", int64(partRoot), "CREATE TABLE part(id text, message_id text, session_id text, time_created integer, data text)")},
		{rowid: 3, payload: testEncodeRecord("index", "idx_message_time", "message", int64(msgIdxRoot), "CREATE INDEX idx_message_time ON message(time_created)")},
		{rowid: 4, payload: testEncodeRecord("index", "idx_part_time", "part", int64(partIdxRoot), "CREATE INDEX idx_part_time ON part(time_created)")},
	})

	pages := map[int][]byte{
		1: masterPage,
		msgRoot: testBuildTableInteriorPage(pageSize, []testTableInteriorEntry{
			{leftChild: msgLeafOld, keyRowID: 1},
			{leftChild: msgLeafMid, keyRowID: 2},
		}, msgLeafNew),
		msgLeafOld: testBuildTableLeafPage(pageSize, false, []testTableCell{
			{rowid: 1, payload: testEncodeRecord("m_old", "s_old", int64(1000), `{"role":"assistant","modelID":"qwen","tokens":{"input":1,"output":1}}`)},
		}),
		msgLeafMid: testBuildTableLeafPage(pageSize, false, []testTableCell{
			{rowid: 2, payload: testEncodeRecord("m_mid", "s_mid", int64(2000), `{"role":"assistant","modelID":"qwen","tokens":{"input":2,"output":2}}`)},
		}),
		msgLeafNew: testBuildTableLeafPage(pageSize, false, []testTableCell{
			{rowid: 3, payload: testEncodeRecord("m_new", "s_new", int64(3000), `{"role":"assistant","modelID":"qwen","tokens":{"input":3,"output":3}}`)},
		}),
		msgIdxRoot: testBuildIndexInteriorPage(pageSize, []testIndexInteriorEntry{
			{leftChild: msgIdxOld, payload: testEncodeRecord(int64(1500), int64(100))},
			{leftChild: msgIdxMid, payload: testEncodeRecord(int64(2500), int64(200))},
		}, msgIdxNew),
		msgIdxOld: testBuildIndexLeafPage(pageSize, [][]byte{
			testEncodeRecord(int64(1000), int64(1)),
		}),
		msgIdxMid: testBuildIndexLeafPage(pageSize, [][]byte{
			testEncodeRecord(int64(2000), int64(2)),
		}),
		msgIdxNew: testBuildIndexLeafPage(pageSize, [][]byte{
			testEncodeRecord(int64(3000), int64(3)),
		}),
		partRoot: testBuildTableLeafPage(pageSize, false, []testTableCell{
			{rowid: 1, payload: testEncodeRecord("p_old", "m_old", "s_old", int64(1000), `{"type":"tool","callID":"c1","tool":"bash","state":{"status":"completed"}}`)},
			{rowid: 2, payload: testEncodeRecord("p_new", "m_new", "s_new", int64(3000), `{"type":"tool","callID":"c2","tool":"read","state":{"status":"completed"}}`)},
		}),
		partIdxRoot: testBuildIndexLeafPage(pageSize, [][]byte{
			testEncodeRecord(int64(1000), int64(1)),
			testEncodeRecord(int64(3000), int64(2)),
		}),
	}

	ra := &sparseSQLiteReaderAt{pageSize: pageSize, fileSize: logicalSize, pages: pages}
	res, err := ReadOpenCodeSQLiteReaderAt(context.Background(), ra, logicalSize, OpenCodeSQLiteLimits{SinceMillis: 2600})
	if err != nil {
		t.Fatalf("SinceMillis=2600: %v", err)
	}
	if len(res.Usage) != 1 || res.Usage[0].MessageID != "m_new" || len(res.Tools) != 1 || res.Tools[0].PartID != "p_new" {
		t.Fatalf("unexpected pushdown result: %+v", res)
	}
	for _, pruned := range []int{msgIdxOld, msgIdxMid, msgLeafOld, msgLeafMid} {
		if ra.reads[pruned] != 0 {
			t.Fatalf("expected page %d to be pruned by time_created index pushdown, read %d times", pruned, ra.reads[pruned])
		}
	}

	raMid := &sparseSQLiteReaderAt{pageSize: pageSize, fileSize: logicalSize, pages: pages}
	resMid, err := ReadOpenCodeSQLiteReaderAt(context.Background(), raMid, logicalSize, OpenCodeSQLiteLimits{SinceMillis: 1600, UntilMillis: 2400})
	if err != nil {
		t.Fatalf("SinceMillis=1600 UntilMillis=2400: %v", err)
	}
	if len(resMid.Usage) != 1 || resMid.Usage[0].MessageID != "m_mid" || len(resMid.Tools) != 0 {
		t.Fatalf("unexpected mid-window result: %+v", resMid)
	}
	for _, pruned := range []int{msgIdxOld, msgIdxNew, msgLeafOld, msgLeafNew} {
		if raMid.reads[pruned] != 0 {
			t.Fatalf("expected page %d to be pruned by [1600,2400) index pushdown, read %d times", pruned, raMid.reads[pruned])
		}
	}
}

// fak-test:runtime fast est=20ms
func TestAuditOpenCodeTableScanSkipsOutOfWindowOverflowPages(t *testing.T) {
	t.Parallel()
	const pageSize = 512
	const (
		msgPage      = 2
		partPage     = 3
		overflowPage = 99
	)
	const logicalSize = int64(100) * pageSize

	bigOldJSON := `{"role":"assistant","modelID":"qwen","pad":"` + string(make([]byte, 700)) + `"}`
	masterPage := testBuildTableLeafPage(pageSize, true, []testTableCell{
		{rowid: 1, payload: testEncodeRecord("table", "message", "message", int64(msgPage), "CREATE TABLE message(id text, session_id text, time_created integer, data text)")},
		{rowid: 2, payload: testEncodeRecord("table", "part", "part", int64(partPage), "CREATE TABLE part(id text, message_id text, session_id text, time_created integer, data text)")},
	})
	msgLeaf := testBuildTableLeafPage(pageSize, false, []testTableCell{
		{rowid: 1, payload: testEncodeRecord("m_old", "s_old", int64(1000), bigOldJSON), overflow: overflowPage},
		{rowid: 2, payload: testEncodeRecord("m_new", "s_new", int64(5000), `{"role":"assistant","modelID":"qwen","tokens":{"input":7,"output":3}}`)},
	})
	partLeaf := testBuildTableLeafPage(pageSize, false, nil)

	ra := &sparseSQLiteReaderAt{
		pageSize: pageSize,
		fileSize: logicalSize,
		pages: map[int][]byte{
			1:            masterPage,
			msgPage:      msgLeaf,
			partPage:     partLeaf,
			overflowPage: make([]byte, pageSize),
		},
	}

	res, err := ReadOpenCodeSQLiteReaderAt(context.Background(), ra, logicalSize, OpenCodeSQLiteLimits{SinceMillis: 4000})
	if err != nil {
		t.Fatalf("ReadOpenCodeSQLiteReaderAt: %v", err)
	}
	if ra.reads[overflowPage] != 0 {
		t.Fatalf("expected out-of-window overflow page %d not to be read, got %d reads", overflowPage, ra.reads[overflowPage])
	}
	if len(res.Usage) != 1 || res.Usage[0].MessageID != "m_new" {
		t.Fatalf("unexpected usage: %+v", res.Usage)
	}
}

// fak-test:runtime fast est=20ms
func TestAuditOpenCodeWiringSincePushdown(t *testing.T) {
	now := time.UnixMilli(3000)
	since := 1000 * time.Millisecond
	wantSinceMillis := now.Add(-since).UnixMilli()

	t.Run("passes_since_millis_to_reader", func(t *testing.T) {
		root := auditOpenCodeFixtureRoot(t)
		var gotLim OpenCodeSQLiteLimits
		auditOpenCodeInject(t, func(_ context.Context, _ string, lim OpenCodeSQLiteLimits) (OpenCodeSQLiteResult, error) {
			gotLim = lim
			return OpenCodeSQLiteResult{Sessions: []string{"s2"}, Parsed: 1}, nil
		})
		res, err := RunAudit(AuditOptions{
			Sources: []AuditSource{{Name: AuditSourceOpencode, Root: root, RootLabel: "opencode/storage"}},
			Since:   since,
			Now:     now,
		})
		if err != nil {
			t.Fatalf("RunAudit: %v", err)
		}
		if gotLim.SinceMillis != wantSinceMillis {
			t.Fatalf("SinceMillis = %d, want %d", gotLim.SinceMillis, wantSinceMillis)
		}
		if len(res.Refusals) != 0 {
			t.Fatalf("unexpected refusals: %+v", res.Refusals)
		}
	})

	t.Run("end_to_end_fixture_since_window", func(t *testing.T) {
		src := writeOpenCodeFixture(t)
		root := filepath.Join(t.TempDir(), "opencode")
		if err := os.Mkdir(root, 0o700); err != nil {
			t.Fatal(err)
		}
		raw, err := os.ReadFile(src)
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(root, auditOpenCodeDB), raw, 0o600); err != nil {
			t.Fatal(err)
		}
		res, err := RunAudit(AuditOptions{
			Sources: []AuditSource{{Name: AuditSourceOpencode, Root: root, RootLabel: "opencode/storage"}},
			Since:   since,
			Now:     now,
		})
		if err != nil {
			t.Fatalf("RunAudit: %v", err)
		}
		if len(res.Refusals) != 0 || len(res.Transcripts) != 1 || res.Transcripts[0].TranscriptID != "s2" {
			t.Fatalf("unexpected since-filtered audit: refusals=%+v transcripts=%+v", res.Refusals, res.Transcripts)
		}
	})
}

// fak-test:runtime fast est=50ms
func TestAuditOpenCodeLiveLocalDB(t *testing.T) {
	if os.Getenv("FAK_TEST_LIVE_OPENCODE_DB") != "1" {
		t.Skip("set FAK_TEST_LIVE_OPENCODE_DB=1 to verify local OpenCode SQLite DB read-only")
	}
	var src AuditSource
	for _, s := range DefaultAuditSources() {
		if s.Name == AuditSourceOpencode {
			src = s
			break
		}
	}
	dbPath := filepath.Join(src.Root, auditOpenCodeDB)
	if _, err := os.Stat(dbPath); err != nil {
		t.Skipf("local OpenCode DB absent: %v", err)
	}
	snap, err := ReadOpenCodeSQLiteContext(context.Background(), dbPath, OpenCodeSQLiteLimits{
		SinceMillis: time.Now().Add(-24 * time.Hour).UnixMilli(),
	})
	if err != nil {
		t.Fatalf("ReadOpenCodeSQLiteContext: %v", err)
	}
	if snap.Truncated || snap.LimitHit != "" {
		t.Fatalf("live OpenCode DB truncated: file_bytes=%d bytes_read=%d limit=%q", snap.FileBytes, snap.BytesRead, snap.LimitHit)
	}
	res, err := RunAudit(AuditOptions{
		Sources: []AuditSource{src},
		Since:   24 * time.Hour,
	})
	if err != nil {
		t.Fatalf("RunAudit: %v", err)
	}
	if len(res.Refusals) != 0 {
		t.Fatalf("expected refused=0 on live OpenCode DB, got %d: %+v", len(res.Refusals), res.Refusals)
	}
	t.Logf("live opencode.db: file_bytes=%d bytes_read=%d parsed=%d unknown=%d sessions=%d refusals=%d",
		snap.FileBytes, snap.BytesRead, snap.Parsed, snap.Unknown, len(snap.Sessions), len(res.Refusals))
}
