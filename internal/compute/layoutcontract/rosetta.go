package layoutcontract

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"regexp"
)

// RosettaSchemaV1 is the frozen schema version for RosettaSpec manifests.
const RosettaSchemaV1 = "rosetta-spec/v1"

// DType names the element data type of a Rosetta tensor binding.
type DType string

const (
	DTypeF32  DType = "f32"
	DTypeF16  DType = "f16"
	DTypeBF16 DType = "bf16"
	DTypeI8   DType = "i8"
	DTypeI32  DType = "i32"
	DTypeU8   DType = "u8"
)

// ByteSize returns the element size in bytes for a closed DType.
func (d DType) ByteSize() (int, error) {
	switch d {
	case DTypeF32, DTypeI32:
		return 4, nil
	case DTypeF16, DTypeBF16:
		return 2, nil
	case DTypeI8, DTypeU8:
		return 1, nil
	default:
		return 0, fmt.Errorf("layoutcontract: unknown dtype %q", d)
	}
}

// ToleranceSpec defines the maximum allowed numerical divergence between a
// scalar reference and a candidate kernel output. When all fields are zero,
// exact ULP-0 equality is required.
type ToleranceSpec struct {
	MaxULP uint64  `json:"max_ulp"`
	MaxAbs float64 `json:"max_abs"`
	MaxRel float64 `json:"max_rel"`
}

// Validate checks that tolerance bounds are finite and non-negative.
func (t ToleranceSpec) Validate() error {
	if math.IsNaN(t.MaxAbs) || math.IsInf(t.MaxAbs, 0) || t.MaxAbs < 0 {
		return fmt.Errorf("layoutcontract: invalid max_abs tolerance %v", t.MaxAbs)
	}
	if math.IsNaN(t.MaxRel) || math.IsInf(t.MaxRel, 0) || t.MaxRel < 0 {
		return fmt.Errorf("layoutcontract: invalid max_rel tolerance %v", t.MaxRel)
	}
	return nil
}

// TensorBinding describes a single tensor's logical shape, element strides,
// dtype, and optional layoutcontract family binding.
type TensorBinding struct {
	Name         string       `json:"name"`
	Shape        []int        `json:"shape"`
	Strides      []int        `json:"strides"`
	DType        DType        `json:"dtype"`
	Family       string       `json:"family,omitempty"`
	StorageOrder StorageOrder `json:"storage_order,omitempty"`
}

// ContiguousStrides returns row-major element strides for shape.
func ContiguousStrides(shape []int) []int {
	if len(shape) == 0 {
		return nil
	}
	strides := make([]int, len(shape))
	acc := 1
	for i := len(shape) - 1; i >= 0; i-- {
		strides[i] = acc
		acc *= shape[i]
	}
	return strides
}

// Validate checks tensor shape, strides, dtype, and optional layoutcontract
// family/storage-order invariants.
func (b TensorBinding) Validate() error {
	if b.Name == "" {
		return errors.New("layoutcontract: tensor binding has empty name")
	}
	if len(b.Shape) == 0 {
		return fmt.Errorf("layoutcontract: tensor %q has empty shape", b.Name)
	}
	for i, dim := range b.Shape {
		if dim <= 0 {
			return fmt.Errorf("layoutcontract: tensor %q shape[%d]=%d must be > 0", b.Name, i, dim)
		}
	}
	if len(b.Strides) != len(b.Shape) {
		return fmt.Errorf("layoutcontract: tensor %q strides len %d != shape len %d", b.Name, len(b.Strides), len(b.Shape))
	}
	for i, s := range b.Strides {
		if s <= 0 {
			return fmt.Errorf("layoutcontract: tensor %q stride[%d]=%d must be > 0", b.Name, i, s)
		}
	}
	if _, err := b.DType.ByteSize(); err != nil {
		return fmt.Errorf("layoutcontract: tensor %q: %w", b.Name, err)
	}
	if b.Family != "" {
		c, err := Get(b.Family)
		if err != nil {
			return fmt.Errorf("layoutcontract: tensor %q: %w", b.Name, err)
		}
		if b.StorageOrder != "" && b.StorageOrder != c.WeightOrder {
			return fmt.Errorf("layoutcontract: tensor %q storage_order %q != %s contract %q",
				b.Name, b.StorageOrder, b.Family, c.WeightOrder)
		}
	}
	return nil
}

// NumElements returns the total logical element count of the tensor.
func (b TensorBinding) NumElements() (int, error) {
	if len(b.Shape) == 0 {
		return 0, fmt.Errorf("layoutcontract: tensor %q has empty shape", b.Name)
	}
	n := 1
	for _, dim := range b.Shape {
		if dim <= 0 {
			return 0, fmt.Errorf("layoutcontract: tensor %q has non-positive dim %d", b.Name, dim)
		}
		if n > math.MaxInt/dim {
			return 0, fmt.Errorf("layoutcontract: tensor %q element count overflows int", b.Name)
		}
		n *= dim
	}
	return n, nil
}

// ByteSize returns the expected byte length of a contiguous buffer for b.
func (b TensorBinding) ByteSize() (int, error) {
	elemBytes, err := b.DType.ByteSize()
	if err != nil {
		return 0, err
	}
	n, err := b.NumElements()
	if err != nil {
		return 0, err
	}
	if n > math.MaxInt/elemBytes {
		return 0, fmt.Errorf("layoutcontract: tensor %q byte size overflows int", b.Name)
	}
	return n * elemBytes, nil
}

// RosettaSpec is a frozen specification for a reference tensor operation,
// binding its op name, shapes, dtypes, layoutcontract strides, numerical
// tolerances, and reference binary fixture SHA256.
type RosettaSpec struct {
	SchemaVersion string          `json:"schema_version"`
	Frozen        bool            `json:"frozen"`
	OpName        string          `json:"op_name"`
	Inputs        []TensorBinding `json:"inputs"`
	Output        TensorBinding   `json:"output"`
	Tolerances    ToleranceSpec   `json:"tolerances"`
	RefBinPath    string          `json:"ref_bin_path,omitempty"`
	RefBinSHA256  string          `json:"ref_bin_sha256"`
}

var sha256HexPattern = regexp.MustCompile(`^[0-9a-f]{64}$`)

// Validate checks all closed invariants of a RosettaSpec.
func (s RosettaSpec) Validate() error {
	if s.SchemaVersion != RosettaSchemaV1 {
		return fmt.Errorf("layoutcontract: rosetta schema_version %q != %q", s.SchemaVersion, RosettaSchemaV1)
	}
	if s.OpName == "" {
		return errors.New("layoutcontract: rosetta spec has empty op_name")
	}
	if len(s.Inputs) == 0 {
		return fmt.Errorf("layoutcontract: rosetta spec %q has no inputs", s.OpName)
	}
	for _, in := range s.Inputs {
		if err := in.Validate(); err != nil {
			return err
		}
	}
	if err := s.Output.Validate(); err != nil {
		return err
	}
	if err := s.Tolerances.Validate(); err != nil {
		return err
	}
	if !sha256HexPattern.MatchString(s.RefBinSHA256) {
		return fmt.Errorf("layoutcontract: rosetta spec %q ref_bin_sha256 %q is not 64 lowercase hex chars", s.OpName, s.RefBinSHA256)
	}
	return nil
}

// ParseRosettaSpec unmarshals and validates a JSON-encoded RosettaSpec.
func ParseRosettaSpec(data []byte) (RosettaSpec, error) {
	var spec RosettaSpec
	if err := json.Unmarshal(data, &spec); err != nil {
		return RosettaSpec{}, fmt.Errorf("layoutcontract: parse rosetta spec: %w", err)
	}
	if err := spec.Validate(); err != nil {
		return RosettaSpec{}, err
	}
	return spec, nil
}

// LoadRosettaSpec reads, unmarshals, and validates a RosettaSpec JSON file.
func LoadRosettaSpec(path string) (RosettaSpec, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return RosettaSpec{}, fmt.Errorf("layoutcontract: read rosetta spec %q: %w", path, err)
	}
	return ParseRosettaSpec(data)
}

// VerifyFixtureBytes checks that data matches spec.RefBinSHA256 and the
// expected byte size of spec.Output.
func VerifyFixtureBytes(spec RosettaSpec, data []byte) error {
	if err := spec.Validate(); err != nil {
		return err
	}
	wantBytes, err := spec.Output.ByteSize()
	if err != nil {
		return err
	}
	if len(data) != wantBytes {
		return fmt.Errorf("layoutcontract: fixture %q byte length %d != expected %d", spec.OpName, len(data), wantBytes)
	}
	sum := sha256.Sum256(data)
	gotHex := hex.EncodeToString(sum[:])
	if gotHex != spec.RefBinSHA256 {
		return fmt.Errorf("layoutcontract: fixture %q sha256 %s != expected %s", spec.OpName, gotHex, spec.RefBinSHA256)
	}
	return nil
}

// LoadAndVerifyFixture loads the binary fixture from binPath (or
// spec.RefBinPath if binPath is empty) and verifies its length and SHA256.
func LoadAndVerifyFixture(spec RosettaSpec, binPath string) ([]byte, error) {
	if binPath == "" {
		binPath = spec.RefBinPath
	}
	if binPath == "" {
		return nil, fmt.Errorf("layoutcontract: rosetta spec %q has no fixture path", spec.OpName)
	}
	data, err := os.ReadFile(binPath)
	if err != nil {
		return nil, fmt.Errorf("layoutcontract: read fixture %q: %w", binPath, err)
	}
	if err := VerifyFixtureBytes(spec, data); err != nil {
		return nil, err
	}
	return data, nil
}

// EncodeF32LE encodes a float32 slice as little-endian IEEE-754 bytes.
func EncodeF32LE(vals []float32) []byte {
	out := make([]byte, len(vals)*4)
	for i, v := range vals {
		binary.LittleEndian.PutUint32(out[i*4:], math.Float32bits(v))
	}
	return out
}

// DecodeF32LE decodes little-endian IEEE-754 bytes into a float32 slice.
func DecodeF32LE(data []byte) ([]float32, error) {
	if len(data)%4 != 0 {
		return nil, fmt.Errorf("layoutcontract: f32 fixture byte length %d is not a multiple of 4", len(data))
	}
	out := make([]float32, len(data)/4)
	for i := range out {
		out[i] = math.Float32frombits(binary.LittleEndian.Uint32(data[i*4:]))
	}
	return out, nil
}

// SHA256Hex returns the lowercase hex SHA256 digest of data.
func SHA256Hex(data []byte) string {
	sum := sha256.Sum256(data)
	return hex.EncodeToString(sum[:])
}
