package targets

import (
	"bytes"
	"encoding/binary"
	"errors"
	"fmt"
	"go/ast"
	"go/format"
	"go/printer"
	"go/token"
	"sort"
	"strings"

	"github.com/anthony-chaudhary/fak/internal/compute/gokernel"
)

const (
	SPIRVMagic     uint32 = 0x07230203
	SPIRVVersion13 uint32 = 0x00010300

	OpName             uint16 = 5
	OpExtInstImport    uint16 = 11
	OpMemoryModel      uint16 = 14
	OpEntryPoint       uint16 = 15
	OpExecutionMode    uint16 = 16
	OpCapability       uint16 = 17
	OpTypeVoid         uint16 = 19
	OpTypeBool         uint16 = 20
	OpTypeInt          uint16 = 21
	OpTypeFloat        uint16 = 22
	OpTypeVector       uint16 = 23
	OpTypeRuntimeArray uint16 = 29
	OpTypeStruct       uint16 = 30
	OpTypePointer      uint16 = 32
	OpTypeFunction     uint16 = 33
	OpFunction         uint16 = 54
	OpFunctionEnd      uint16 = 56
	OpVariable         uint16 = 59
	OpLoad             uint16 = 61
	OpDecorate         uint16 = 71
	OpMemberDecorate   uint16 = 72
	OpCompositeExtract uint16 = 81
	OpLabel            uint16 = 248
	OpReturn           uint16 = 253

	CapabilityShader  uint32 = 1
	CapabilityFloat64 uint32 = 10
	CapabilityInt64   uint32 = 11

	AddressingModelLogical uint32 = 0
	MemoryModelGLSL450     uint32 = 1

	ExecutionModelGLCompute uint32 = 5
	ExecutionModeLocalSize  uint32 = 17

	StorageClassInput         uint32 = 1
	StorageClassUniform       uint32 = 2
	StorageClassStorageBuffer uint32 = 12

	DecorationBlock         uint32 = 2
	DecorationArrayStride   uint32 = 6
	DecorationBuiltIn       uint32 = 11
	DecorationBinding       uint32 = 33
	DecorationDescriptorSet uint32 = 34
	DecorationOffset        uint32 = 35

	BuiltInGlobalInvocationId uint32 = 28
)

type SPIRVOptions struct {
	LocalSize [3]uint32
}

func EmitSPIRV(k *gokernel.KernelIR) ([]byte, error) {
	return EmitSPIRVWithOptions(k, SPIRVOptions{LocalSize: [3]uint32{64, 1, 1}})
}

func EmitSPIRVWithOptions(k *gokernel.KernelIR, opts SPIRVOptions) ([]byte, error) {
	if k == nil || k.FuncDecl == nil || k.FuncDecl.Body == nil {
		return nil, errors.New("targets: nil KernelIR or missing entry function body")
	}
	if opts.LocalSize[0] == 0 {
		opts.LocalSize[0] = 64
	}
	if opts.LocalSize[1] == 0 {
		opts.LocalSize[1] = 1
	}
	if opts.LocalSize[2] == 0 {
		opts.LocalSize[2] = 1
	}

	b := &spirvBuilder{
		nextID:  1,
		typeIDs: make(map[string]uint32),
	}

	var caps, extInsts, memModel, entryPoints, execModes, names, annotations, typesVars, funcs []uint32

	needFloat64 := false
	needInt64 := false
	for _, p := range k.Params {
		if p.TypeName == "float64" || p.ElemType == "float64" {
			needFloat64 = true
		}
		if p.TypeName == "int64" || p.TypeName == "uint64" || p.ElemType == "int64" || p.ElemType == "uint64" {
			needInt64 = true
		}
	}

	appendInst(&caps, OpCapability, CapabilityShader)
	if needFloat64 {
		appendInst(&caps, OpCapability, CapabilityFloat64)
	}
	if needInt64 {
		appendInst(&caps, OpCapability, CapabilityInt64)
	}

	glslExtID := b.allocID()
	appendInst(&extInsts, OpExtInstImport, append([]uint32{glslExtID}, encodeSPIRVString("GLSL.std.450")...)...)

	appendInst(&memModel, OpMemoryModel, AddressingModelLogical, MemoryModelGLSL450)

	entryFnID := b.allocID()
	appendInst(&names, OpName, append([]uint32{entryFnID}, encodeSPIRVString(k.Name)...)...)

	voidID := b.allocID()
	appendInst(&typesVars, OpTypeVoid, voidID)

	fnTypeID := b.allocID()
	appendInst(&typesVars, OpTypeFunction, fnTypeID, voidID)

	var ifaceIDs []uint32
	var gidVarID, uvec3ID, u32ID uint32
	if k.UsesGrid {
		u32ID = b.ensureType(&typesVars, "uint32")
		uvec3ID = b.ensureType(&typesVars, "uvec3")
		ptrInputUVec3ID := b.allocID()
		appendInst(&typesVars, OpTypePointer, ptrInputUVec3ID, StorageClassInput, uvec3ID)
		gidVarID = b.allocID()
		appendInst(&typesVars, OpVariable, ptrInputUVec3ID, gidVarID, StorageClassInput)
		appendInst(&annotations, OpDecorate, gidVarID, DecorationBuiltIn, BuiltInGlobalInvocationId)
		appendInst(&names, OpName, append([]uint32{gidVarID}, encodeSPIRVString("gl_GlobalInvocationID")...)...)
		ifaceIDs = append(ifaceIDs, gidVarID)
	}

	var uniformParams []gokernel.KernelParam
	var binding uint32
	for _, p := range k.Params {
		switch p.Kind {
		case gokernel.ParamGridCtx:
			continue
		case gokernel.ParamSlice, gokernel.ParamPointer:
			elemTypeID := b.ensureType(&typesVars, p.ElemType)
			stride := spirvTypeSize(p.ElemType)
			rtArrID := b.allocID()
			appendInst(&typesVars, OpTypeRuntimeArray, rtArrID, elemTypeID)
			appendInst(&annotations, OpDecorate, rtArrID, DecorationArrayStride, stride)

			bufStructID := b.allocID()
			appendInst(&typesVars, OpTypeStruct, bufStructID, rtArrID)
			appendInst(&annotations, OpDecorate, bufStructID, DecorationBlock)
			appendInst(&annotations, OpMemberDecorate, bufStructID, 0, DecorationOffset, 0)

			ptrSBID := b.allocID()
			appendInst(&typesVars, OpTypePointer, ptrSBID, StorageClassStorageBuffer, bufStructID)

			bufVarID := b.allocID()
			appendInst(&typesVars, OpVariable, ptrSBID, bufVarID, StorageClassStorageBuffer)
			appendInst(&annotations, OpDecorate, bufVarID, DecorationDescriptorSet, 0)
			appendInst(&annotations, OpDecorate, bufVarID, DecorationBinding, binding)
			appendInst(&names, OpName, append([]uint32{bufVarID}, encodeSPIRVString(p.Name)...)...)
			binding++
		case gokernel.ParamScalar, gokernel.ParamVector:
			uniformParams = append(uniformParams, p)
		default:
			return nil, fmt.Errorf("targets: unsupported SPIR-V parameter kind %s for %q", p.Kind, p.Name)
		}
	}

	if len(uniformParams) > 0 {
		memberTypes := make([]uint32, 0, len(uniformParams))
		var offset uint32
		uniformStructID := b.allocID()
		for i, up := range uniformParams {
			mt := b.ensureType(&typesVars, up.TypeName)
			memberTypes = append(memberTypes, mt)
			align := spirvTypeAlign(up.TypeName)
			if align > 1 {
				offset = (offset + align - 1) &^ (align - 1)
			}
			appendInst(&annotations, OpMemberDecorate, uniformStructID, uint32(i), DecorationOffset, offset)
			offset += spirvTypeSize(up.TypeName)
		}
		appendInst(&typesVars, OpTypeStruct, append([]uint32{uniformStructID}, memberTypes...)...)
		appendInst(&annotations, OpDecorate, uniformStructID, DecorationBlock)

		ptrUniformID := b.allocID()
		appendInst(&typesVars, OpTypePointer, ptrUniformID, StorageClassUniform, uniformStructID)

		uniformVarID := b.allocID()
		appendInst(&typesVars, OpVariable, ptrUniformID, uniformVarID, StorageClassUniform)
		appendInst(&annotations, OpDecorate, uniformVarID, DecorationDescriptorSet, 0)
		appendInst(&annotations, OpDecorate, uniformVarID, DecorationBinding, binding)
		appendInst(&names, OpName, append([]uint32{uniformVarID}, encodeSPIRVString("_params")...)...)
	}

	epOperands := []uint32{ExecutionModelGLCompute, entryFnID}
	epOperands = append(epOperands, encodeSPIRVString(k.Name)...)
	epOperands = append(epOperands, ifaceIDs...)
	appendInst(&entryPoints, OpEntryPoint, epOperands...)

	appendInst(&execModes, OpExecutionMode, entryFnID, ExecutionModeLocalSize, opts.LocalSize[0], opts.LocalSize[1], opts.LocalSize[2])

	appendInst(&funcs, OpFunction, voidID, entryFnID, 0, fnTypeID)
	entryLabelID := b.allocID()
	appendInst(&funcs, OpLabel, entryLabelID)
	if k.UsesGrid {
		gidValID := b.allocID()
		appendInst(&funcs, OpLoad, uvec3ID, gidValID, gidVarID)
		gidXID := b.allocID()
		appendInst(&funcs, OpCompositeExtract, u32ID, gidXID, gidValID, 0)
	}
	appendInst(&funcs, OpReturn)
	appendInst(&funcs, OpFunctionEnd)

	totalWords := 5 + len(caps) + len(extInsts) + len(memModel) + len(entryPoints) + len(execModes) + len(names) + len(annotations) + len(typesVars) + len(funcs)
	words := make([]uint32, 0, totalWords)
	words = append(words, SPIRVMagic, SPIRVVersion13, 0, b.nextID, 0)
	words = append(words, caps...)
	words = append(words, extInsts...)
	words = append(words, memModel...)
	words = append(words, entryPoints...)
	words = append(words, execModes...)
	words = append(words, names...)
	words = append(words, annotations...)
	words = append(words, typesVars...)
	words = append(words, funcs...)

	out := make([]byte, len(words)*4)
	for i, w := range words {
		binary.LittleEndian.PutUint32(out[i*4:], w)
	}
	return out, nil
}

type spirvBuilder struct {
	nextID  uint32
	typeIDs map[string]uint32
}

func (b *spirvBuilder) allocID() uint32 {
	id := b.nextID
	b.nextID++
	return id
}

func (b *spirvBuilder) ensureType(section *[]uint32, name string) uint32 {
	if id, ok := b.typeIDs[name]; ok {
		return id
	}
	switch name {
	case "bool":
		id := b.allocID()
		appendInst(section, OpTypeBool, id)
		b.typeIDs[name] = id
		return id
	case "int", "int32":
		id := b.allocID()
		appendInst(section, OpTypeInt, id, 32, 1)
		b.typeIDs[name] = id
		return id
	case "uint", "uint32":
		id := b.allocID()
		appendInst(section, OpTypeInt, id, 32, 0)
		b.typeIDs[name] = id
		return id
	case "int64":
		id := b.allocID()
		appendInst(section, OpTypeInt, id, 64, 1)
		b.typeIDs[name] = id
		return id
	case "uint64":
		id := b.allocID()
		appendInst(section, OpTypeInt, id, 64, 0)
		b.typeIDs[name] = id
		return id
	case "float32":
		id := b.allocID()
		appendInst(section, OpTypeFloat, id, 32)
		b.typeIDs[name] = id
		return id
	case "float64":
		id := b.allocID()
		appendInst(section, OpTypeFloat, id, 64)
		b.typeIDs[name] = id
		return id
	case "uvec3":
		elem := b.ensureType(section, "uint32")
		id := b.allocID()
		appendInst(section, OpTypeVector, id, elem, 3)
		b.typeIDs[name] = id
		return id
	case "[4]float32":
		elem := b.ensureType(section, "float32")
		id := b.allocID()
		appendInst(section, OpTypeVector, id, elem, 4)
		b.typeIDs[name] = id
		return id
	default:
		elem := b.ensureType(section, "float32")
		return elem
	}
}

func spirvTypeSize(name string) uint32 {
	switch name {
	case "bool", "int", "int32", "uint", "uint32", "float32":
		return 4
	case "int64", "uint64", "float64":
		return 8
	case "[4]float32":
		return 16
	default:
		return 4
	}
}

func spirvTypeAlign(name string) uint32 {
	switch name {
	case "int64", "uint64", "float64":
		return 8
	case "[4]float32":
		return 16
	default:
		return 4
	}
}

func appendInst(dst *[]uint32, opcode uint16, operands ...uint32) {
	wordCount := uint32(1 + len(operands))
	*dst = append(*dst, (wordCount<<16)|uint32(opcode))
	*dst = append(*dst, operands...)
}

func encodeSPIRVString(s string) []uint32 {
	raw := append([]byte(s), 0)
	for len(raw)%4 != 0 {
		raw = append(raw, 0)
	}
	words := make([]uint32, len(raw)/4)
	for i := range words {
		words[i] = binary.LittleEndian.Uint32(raw[i*4:])
	}
	return words
}

func EmitCPUFallback(k *gokernel.KernelIR) (string, error) {
	if k == nil || k.FuncDecl == nil || k.FuncDecl.Body == nil {
		return "", errors.New("targets: nil KernelIR or missing entry function body")
	}

	pkgName := k.PackageName
	if pkgName == "" {
		pkgName = "kernel"
	}

	var ctxParamName string
	var params []string
	params = append(params, "grid [3]int", "block [3]int")
	for _, p := range k.Params {
		if p.Kind == gokernel.ParamGridCtx {
			ctxParamName = p.Name
			continue
		}
		params = append(params, fmt.Sprintf("%s %s", p.Name, p.TypeName))
	}
	if ctxParamName == "" {
		ctxParamName = "_ctx"
	}

	var b strings.Builder
	fmt.Fprintf(&b, "package %s\n\n", pkgName)
	b.WriteString("import \"github.com/anthony-chaudhary/fak/internal/compute/gokernel\"\n\n")

	if k.File != nil {
		for _, decl := range k.File.Decls {
			gd, ok := decl.(*ast.GenDecl)
			if !ok || gd.Tok != token.CONST {
				continue
			}
			var buf bytes.Buffer
			if err := printer.Fprint(&buf, k.FileSet, gd); err != nil {
				return "", err
			}
			b.WriteString(buf.String())
			b.WriteString("\n\n")
		}
	}

	helperNames := make([]string, 0, len(k.Helpers))
	for name := range k.Helpers {
		helperNames = append(helperNames, name)
	}
	sort.Strings(helperNames)
	for _, name := range helperNames {
		fn := k.Helpers[name]
		var buf bytes.Buffer
		if err := printer.Fprint(&buf, k.FileSet, fn); err != nil {
			return "", err
		}
		b.WriteString(rewriteCPUFallbackCalls(buf.String(), ctxParamName))
		b.WriteString("\n\n")
	}

	var bodyBuf bytes.Buffer
	if err := printer.Fprint(&bodyBuf, k.FileSet, k.FuncDecl.Body); err != nil {
		return "", err
	}
	bodyStr := rewriteCPUFallbackCalls(bodyBuf.String(), ctxParamName)

	fmt.Fprintf(&b, "func Run%sCPU(%s) {\n", k.Name, strings.Join(params, ", "))
	fmt.Fprintf(&b, "\tgokernel.RunCPUGrid(grid, block, func(%s gokernel.GridCtx) %s)\n", ctxParamName, bodyStr)
	b.WriteString("}\n")

	formatted, err := format.Source([]byte(b.String()))
	if err != nil {
		return "", fmt.Errorf("targets: format CPU fallback source: %w", err)
	}
	return string(formatted), nil
}

func rewriteCPUFallbackCalls(src, ctxName string) string {
	replacements := []struct {
		old string
		new string
	}{
		{"Gid()", ctxName + ".Gid()"},
		{"Tid()", ctxName + ".Tid()"},
		{"Bid()", ctxName + ".Bid()"},
		{"ThreadIdx", ctxName + ".ThreadIdx"},
		{"BlockIdx", ctxName + ".BlockIdx"},
		{"BlockDim", ctxName + ".BlockDim"},
		{"GridDim", ctxName + ".GridDim"},
		{"Load4(", "gokernel.Load4("},
		{"Store4(", "gokernel.Store4("},
		{"Exp32(", "gokernel.Exp32("},
		{"Sqrt32(", "gokernel.Sqrt32("},
		{"Rsqrt32(", "gokernel.Rsqrt32("},
		{"Fma32(", "gokernel.Fma32("},
		{"Abs32(", "gokernel.Abs32("},
		{"Min32(", "gokernel.Min32("},
		{"Max32(", "gokernel.Max32("},
		{"Clamp32(", "gokernel.Clamp32("},
	}
	out := src
	for _, r := range replacements {
		if strings.HasPrefix(r.old, "ThreadIdx") || strings.HasPrefix(r.old, "BlockIdx") || strings.HasPrefix(r.old, "BlockDim") || strings.HasPrefix(r.old, "GridDim") {
			out = replaceStandaloneIdent(out, r.old, r.new)
		} else {
			out = replaceCallPrefix(out, r.old, r.new)
		}
	}
	return out
}

func replaceStandaloneIdent(src, ident, repl string) string {
	var b strings.Builder
	i := 0
	for i < len(src) {
		idx := strings.Index(src[i:], ident)
		if idx < 0 {
			b.WriteString(src[i:])
			break
		}
		pos := i + idx
		end := pos + len(ident)
		prevOK := pos == 0 || (!isIdentChar(src[pos-1]) && src[pos-1] != '.')
		nextOK := end == len(src) || !isIdentChar(src[end])
		b.WriteString(src[i:pos])
		if prevOK && nextOK {
			b.WriteString(repl)
		} else {
			b.WriteString(ident)
		}
		i = end
	}
	return b.String()
}

func replaceCallPrefix(src, call, repl string) string {
	var b strings.Builder
	i := 0
	for i < len(src) {
		idx := strings.Index(src[i:], call)
		if idx < 0 {
			b.WriteString(src[i:])
			break
		}
		pos := i + idx
		prevOK := pos == 0 || (!isIdentChar(src[pos-1]) && src[pos-1] != '.')
		b.WriteString(src[i:pos])
		if prevOK {
			b.WriteString(repl)
		} else {
			b.WriteString(call)
		}
		i = pos + len(call)
	}
	return b.String()
}

func isIdentChar(c byte) bool {
	return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_'
}
