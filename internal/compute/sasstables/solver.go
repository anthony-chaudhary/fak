package sasstables

import (
	"bytes"
	"errors"
	"fmt"
	"go/format"
	"math/bits"
	"slices"
	"strings"
)

var (
	ErrInconsistentSystem = errors.New("sasstables: inconsistent GF(2) linear system")
	ErrDimensionMismatch  = errors.New("sasstables: GF(2) dimension mismatch")
	ErrEmptySamples       = errors.New("sasstables: no observation samples")
)

type GF2Vec struct {
	Len   int
	Words []uint64
}

func NewGF2Vec(length int) GF2Vec {
	if length <= 0 {
		return GF2Vec{}
	}
	return GF2Vec{
		Len:   length,
		Words: make([]uint64, (length+63)/64),
	}
}

func (v GF2Vec) Bit(i int) bool {
	if i < 0 || i >= v.Len {
		return false
	}
	return ((v.Words[i/64] >> uint(i%64)) & 1) != 0
}

func (v GF2Vec) Set(i int, val bool) {
	if i < 0 || i >= v.Len {
		return
	}
	mask := uint64(1) << uint(i%64)
	if val {
		v.Words[i/64] |= mask
	} else {
		v.Words[i/64] &^= mask
	}
}

func (v GF2Vec) Weight() int {
	total := 0
	for _, w := range v.Words {
		total += bits.OnesCount64(w)
	}
	return total
}

func (v GF2Vec) BitIndices() []int {
	var out []int
	for i := range v.Len {
		if v.Bit(i) {
			out = append(out, i)
		}
	}
	return out
}

func (v GF2Vec) ToWord128() Word128 {
	var w Word128
	if len(v.Words) > 0 {
		w.Lo = v.Words[0]
	}
	if len(v.Words) > 1 {
		w.Hi = v.Words[1]
	}
	return w
}

type GF2Matrix struct {
	Rows   int
	Cols   int
	stride int
	Data   []uint64
}

func NewGF2Matrix(rows, cols int) *GF2Matrix {
	if rows < 0 {
		rows = 0
	}
	if cols < 0 {
		cols = 0
	}
	stride := (cols + 63) / 64
	return &GF2Matrix{
		Rows:   rows,
		Cols:   cols,
		stride: stride,
		Data:   make([]uint64, rows*stride),
	}
}

func FromWords128(words []Word128) *GF2Matrix {
	m := NewGF2Matrix(len(words), 128)
	for i, w := range words {
		base := i * m.stride
		m.Data[base] = w.Lo
		m.Data[base+1] = w.Hi
	}
	return m
}

func (m *GF2Matrix) Clone() *GF2Matrix {
	cp := &GF2Matrix{
		Rows:   m.Rows,
		Cols:   m.Cols,
		stride: m.stride,
		Data:   make([]uint64, len(m.Data)),
	}
	copy(cp.Data, m.Data)
	return cp
}

func (m *GF2Matrix) Get(r, c int) bool {
	if r < 0 || r >= m.Rows || c < 0 || c >= m.Cols {
		return false
	}
	return ((m.Data[r*m.stride+c/64] >> uint(c%64)) & 1) != 0
}

func (m *GF2Matrix) Set(r, c int, val bool) {
	if r < 0 || r >= m.Rows || c < 0 || c >= m.Cols {
		return
	}
	idx := r*m.stride + c/64
	mask := uint64(1) << uint(c%64)
	if val {
		m.Data[idx] |= mask
	} else {
		m.Data[idx] &^= mask
	}
}

func (m *GF2Matrix) swapRows(a, b int) {
	if a == b {
		return
	}
	oa := a * m.stride
	ob := b * m.stride
	for k := range m.stride {
		m.Data[oa+k], m.Data[ob+k] = m.Data[ob+k], m.Data[oa+k]
	}
}

func (m *GF2Matrix) xorRow(dst, src int) {
	od := dst * m.stride
	os := src * m.stride
	for k := range m.stride {
		m.Data[od+k] ^= m.Data[os+k]
	}
}

func (m *GF2Matrix) RREF() (*GF2Matrix, []int) {
	rref := m.Clone()
	var pivots []int
	pivotRow := 0

	for col := 0; col < rref.Cols && pivotRow < rref.Rows; col++ {
		found := -1
		for r := pivotRow; r < rref.Rows; r++ {
			if rref.Get(r, col) {
				found = r
				break
			}
		}
		if found < 0 {
			continue
		}
		rref.swapRows(pivotRow, found)
		for r := range rref.Rows {
			if r != pivotRow && rref.Get(r, col) {
				rref.xorRow(r, pivotRow)
			}
		}
		pivots = append(pivots, col)
		pivotRow++
	}
	return rref, pivots
}

func (m *GF2Matrix) Rank() int {
	_, pivots := m.RREF()
	return len(pivots)
}

func (m *GF2Matrix) Nullspace() []GF2Vec {
	if m.Cols == 0 {
		return nil
	}
	rref, pivots := m.RREF()
	isPivot := make([]bool, m.Cols)
	for _, p := range pivots {
		isPivot[p] = true
	}

	basis := make([]GF2Vec, 0, m.Cols-len(pivots))
	for freeCol := range m.Cols {
		if isPivot[freeCol] {
			continue
		}
		v := NewGF2Vec(m.Cols)
		v.Set(freeCol, true)
		for rowIdx, pivCol := range pivots {
			if rref.Get(rowIdx, freeCol) {
				v.Set(pivCol, true)
			}
		}
		basis = append(basis, v)
	}
	return basis
}

func (m *GF2Matrix) MulVec(x GF2Vec) []bool {
	out := make([]bool, m.Rows)
	for r := range m.Rows {
		base := r * m.stride
		parity := 0
		for k := range m.stride {
			if k < len(x.Words) {
				parity ^= bits.OnesCount64(m.Data[base+k]&x.Words[k]) & 1
			}
		}
		out[r] = parity != 0
	}
	return out
}

func (m *GF2Matrix) Solve(b []bool) (GF2Vec, bool) {
	if len(b) != m.Rows {
		return GF2Vec{}, false
	}
	aug := NewGF2Matrix(m.Rows, m.Cols+1)
	for r := range m.Rows {
		copy(aug.Data[r*aug.stride:r*aug.stride+m.stride], m.Data[r*m.stride:(r+1)*m.stride])
		if b[r] {
			aug.Set(r, m.Cols, true)
		}
	}
	rref, pivots := aug.RREF()
	for _, p := range pivots {
		if p == m.Cols {
			return GF2Vec{}, false
		}
	}
	x := NewGF2Vec(m.Cols)
	for rowIdx, pivCol := range pivots {
		if rref.Get(rowIdx, m.Cols) {
			x.Set(pivCol, true)
		}
	}
	return x, true
}

func RecoverInvariantBasis(deltas []Word128) []Word128 {
	m := FromWords128(deltas)
	ns := m.Nullspace()
	out := make([]Word128, len(ns))
	for i, v := range ns {
		out[i] = v.ToWord128()
	}
	return out
}

type FieldSample struct {
	Word  Word128
	Value uint64
}

func RecoverFieldBits(base Word128, baseVal uint64, samples []FieldSample, width uint8, kind FieldKind) ([]BitRange, error) {
	if len(samples) == 0 {
		return nil, ErrEmptySamples
	}
	if width == 0 || width > 64 {
		return nil, fmt.Errorf("%w: width %d", ErrInvalidBitRange, width)
	}

	deltas := make([]Word128, len(samples))
	for i, s := range samples {
		deltas[i] = s.Word.XOR(base)
	}
	m := FromWords128(deltas)

	type bitBinding struct {
		insnBit  uint8
		valueBit uint8
	}
	bindings := make([]bitBinding, 0, width)
	rhs := make([]bool, len(samples))

	for k := range width {
		for i, s := range samples {
			rhs[i] = (((s.Value ^ baseVal) >> k) & 1) != 0
		}
		sol, ok := m.Solve(rhs)
		if !ok {
			return nil, fmt.Errorf("%w: value bit %d", ErrInconsistentSystem, k)
		}
		indices := sol.BitIndices()
		if len(indices) != 1 {
			return nil, fmt.Errorf("%w: value bit %d mapped to %d bits", ErrInconsistentSystem, k, len(indices))
		}
		bindings = append(bindings, bitBinding{
			insnBit:  uint8(indices[0]),
			valueBit: k,
		})
	}

	var ranges []BitRange
	for i := 0; i < len(bindings); {
		startInsn := bindings[i].insnBit
		startVal := bindings[i].valueBit
		endInsn := startInsn
		j := i + 1
		for j < len(bindings) &&
			bindings[j].insnBit == endInsn+1 &&
			bindings[j].valueBit == startVal+uint8(j-i) {
			endInsn = bindings[j].insnBit
			j++
		}
		name := string(kind)
		if len(ranges) > 0 {
			name = fmt.Sprintf("%s_%d", kind, len(ranges))
		}
		ranges = append(ranges, BitRange{
			Name:  name,
			Kind:  kind,
			LoBit: startInsn,
			Width: endInsn - startInsn + 1,
			Shift: startVal,
		})
		i = j
	}
	return ranges, nil
}

func EmitGoTable(pkgName string, table SMArchTable) ([]byte, error) {
	if pkgName == "" {
		pkgName = "sasstables"
	}
	if table.Arch == "" {
		return nil, ErrUnknownArch
	}
	if table.SchemaVersion == "" {
		table.SchemaVersion = SchemaVersion
	}

	templates := make([]OpTemplate, len(table.Templates))
	copy(templates, table.Templates)
	slices.SortFunc(templates, func(a, b OpTemplate) int {
		return strings.Compare(a.Name, b.Name)
	})
	for i := range templates {
		fields := make([]BitRange, len(templates[i].Fields))
		copy(fields, templates[i].Fields)
		slices.SortFunc(fields, func(a, b BitRange) int {
			if a.LoBit != b.LoBit {
				return int(a.LoBit) - int(b.LoBit)
			}
			return strings.Compare(a.Name, b.Name)
		})
		templates[i].Fields = fields
		templates[i].ProvenanceSHA256 = templates[i].ComputeProvenance()
	}
	table.Templates = templates
	table.ProvenanceSHA256 = table.ComputeProvenance()

	varName := "Generated" + sanitizeArchIdent(table.Arch) + "Table"

	var buf bytes.Buffer
	fmt.Fprintf(&buf, "package %s\n\n", pkgName)
	fmt.Fprintf(&buf, "var %s = SMArchTable{\n", varName)
	fmt.Fprintf(&buf, "\tSchemaVersion: %q,\n", table.SchemaVersion)
	fmt.Fprintf(&buf, "\tArch: %q,\n", table.Arch)
	fmt.Fprintf(&buf, "\tMajor: %d,\n", table.Major)
	fmt.Fprintf(&buf, "\tMinor: %d,\n", table.Minor)
	fmt.Fprintf(&buf, "\tParamBase: 0x%x,\n", table.ParamBase)
	fmt.Fprintf(&buf, "\tSMemBase: 0x%x,\n", table.SMemBase)
	fmt.Fprintf(&buf, "\tUniformDescOffset: 0x%x,\n", table.UniformDescOffset)
	fmt.Fprintf(&buf, "\tHasTMEM: %t,\n", table.HasTMEM)
	fmt.Fprintf(&buf, "\tHasTCGen05: %t,\n", table.HasTCGen05)
	fmt.Fprintf(&buf, "\tMMAKind: %q,\n", table.MMAKind)
	fmt.Fprintf(&buf, "\tControlLoBit: %d,\n", table.ControlLoBit)
	fmt.Fprintf(&buf, "\tControlWidth: %d,\n", table.ControlWidth)
	fmt.Fprintf(&buf, "\tProvenanceSHA256: %q,\n", table.ProvenanceSHA256)
	fmt.Fprintf(&buf, "\tTemplates: []OpTemplate{\n")
	for _, tmpl := range table.Templates {
		fmt.Fprintf(&buf, "\t\t{\n")
		fmt.Fprintf(&buf, "\t\t\tName: %q,\n", tmpl.Name)
		fmt.Fprintf(&buf, "\t\t\tMnemonic: %q,\n", tmpl.Mnemonic)
		fmt.Fprintf(&buf, "\t\t\tPTXSeed: %q,\n", tmpl.PTXSeed)
		fmt.Fprintf(&buf, "\t\t\tBase: Word128{Lo: 0x%016x, Hi: 0x%016x},\n", tmpl.Base.Lo, tmpl.Base.Hi)
		fmt.Fprintf(&buf, "\t\t\tProvenanceSHA256: %q,\n", tmpl.ProvenanceSHA256)
		fmt.Fprintf(&buf, "\t\t\tFields: []BitRange{\n")
		for _, f := range tmpl.Fields {
			fmt.Fprintf(
				&buf,
				"\t\t\t\t{Name: %q, Kind: FieldKind(%q), LoBit: %d, Width: %d, Signed: %t, Shift: %d},\n",
				f.Name, string(f.Kind), f.LoBit, f.Width, f.Signed, f.Shift,
			)
		}
		fmt.Fprintf(&buf, "\t\t\t},\n")
		fmt.Fprintf(&buf, "\t\t},\n")
	}
	fmt.Fprintf(&buf, "\t},\n")
	fmt.Fprintf(&buf, "}\n")

	formatted, err := format.Source(buf.Bytes())
	if err != nil {
		return nil, fmt.Errorf("sasstables: format emitted go table: %w", err)
	}
	return formatted, nil
}

func sanitizeArchIdent(arch string) string {
	var b strings.Builder
	for _, r := range arch {
		if (r >= 'a' && r <= 'z') || (r >= 'A' && r <= 'Z') || (r >= '0' && r <= '9') {
			b.WriteRune(r)
		}
	}
	s := strings.ToUpper(b.String())
	if s == "" {
		return "SM"
	}
	return s
}
