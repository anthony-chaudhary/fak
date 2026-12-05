package gateway

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"regexp/syntax"
	"slices"
	"strconv"
	"strings"
	"unicode/utf8"
)

type GrammarOptions struct {
	CompactJSON                bool
	StrictAdditionalProperties bool
}

type jsonSchemaCompiler struct {
	opts     GrammarOptions
	rootRaw  json.RawMessage
	g        *cfgBuilder
	refRules map[string]int

	wsRule     int
	nullRule   int
	boolRule   int
	intRule    int
	numRule    int
	stringRule int
	anyRule    int
	seqCounter int
}

func CompileJSONSchemaGrammar(schema []byte, opts GrammarOptions) (*CompiledGrammar, error) {
	trimmed := bytes.TrimSpace(schema)
	if len(trimmed) == 0 {
		return nil, fmt.Errorf("%w: empty schema", ErrInvalidGrammar)
	}
	if len(trimmed) > maxGrammarSchemaBytes {
		return nil, fmt.Errorf("%w: schema size %d exceeds %d bytes", ErrUnsupportedGrammar, len(trimmed), maxGrammarSchemaBytes)
	}
	if !json.Valid(trimmed) {
		return nil, fmt.Errorf("%w: malformed JSON schema", ErrInvalidGrammar)
	}

	c := &jsonSchemaCompiler{
		opts:     opts,
		rootRaw:  trimmed,
		g:        newCFGBuilder(),
		refRules: make(map[string]int),
		wsRule:   -1,
		nullRule: -1,
		boolRule: -1,
		intRule:  -1,
		numRule:  -1,
		anyRule:  -1,
	}
	c.stringRule = -1
	rootRule, err := c.compileNode(trimmed, 0)
	if err != nil {
		return nil, err
	}
	return c.g.finalize(rootRule)
}

func (c *jsonSchemaCompiler) getWSRule() (int, error) {
	if c.wsRule >= 0 {
		return c.wsRule, nil
	}
	r, err := c.g.newRule("json_ws")
	if err != nil {
		return -1, err
	}
	if err := c.g.addProd(r); err != nil {
		return -1, err
	}
	if !c.opts.CompactJSON {
		var ws byteSet
		ws.add(' ')
		ws.add('\t')
		ws.add('\n')
		ws.add('\r')
		if err := c.g.addProd(r, cfgSym{rule: r}, cfgSym{isTerm: true, term: ws}); err != nil {
			return -1, err
		}
	}
	c.wsRule = r
	return r, nil
}

func (c *jsonSchemaCompiler) getNullRule() (int, error) {
	if c.nullRule >= 0 {
		return c.nullRule, nil
	}
	r, err := c.g.newRule("json_null")
	if err != nil {
		return -1, err
	}
	if err := c.g.addLiteralProd(r, []byte("null")); err != nil {
		return -1, err
	}
	c.nullRule = r
	return r, nil
}

func (c *jsonSchemaCompiler) getBoolRule() (int, error) {
	if c.boolRule >= 0 {
		return c.boolRule, nil
	}
	r, err := c.g.newRule("json_bool")
	if err != nil {
		return -1, err
	}
	if err := c.g.addLiteralProd(r, []byte("true")); err != nil {
		return -1, err
	}
	if err := c.g.addLiteralProd(r, []byte("false")); err != nil {
		return -1, err
	}
	c.boolRule = r
	return r, nil
}

func (c *jsonSchemaCompiler) getDigitsRules() (int, int, error) {
	nz := byteSet{}
	nz.addRange('1', '9')
	dig := byteSet{}
	dig.addRange('0', '9')

	digStar, err := c.g.namedRule("json_digits_star")
	if err != nil {
		return -1, -1, err
	}
	if len(c.g.rules[digStar].prods) == 0 {
		if err := c.g.addProd(digStar); err != nil {
			return -1, -1, err
		}
		if err := c.g.addProd(digStar, cfgSym{rule: digStar}, cfgSym{isTerm: true, term: dig}); err != nil {
			return -1, -1, err
		}
	}

	intMag, err := c.g.namedRule("json_int_mag")
	if err != nil {
		return -1, -1, err
	}
	if len(c.g.rules[intMag].prods) == 0 {
		if err := c.g.addProd(intMag, cfgSym{isTerm: true, term: singleByteSet('0')}); err != nil {
			return -1, -1, err
		}
		if err := c.g.addProd(intMag, cfgSym{isTerm: true, term: nz}, cfgSym{rule: digStar}); err != nil {
			return -1, -1, err
		}
	}
	return intMag, digStar, nil
}

func (c *jsonSchemaCompiler) getIntRule() (int, error) {
	if c.intRule >= 0 {
		return c.intRule, nil
	}
	intMag, _, err := c.getDigitsRules()
	if err != nil {
		return -1, err
	}
	r, err := c.g.newRule("json_int")
	if err != nil {
		return -1, err
	}
	if err := c.g.addProd(r, cfgSym{rule: intMag}); err != nil {
		return -1, err
	}
	if err := c.g.addProd(r, cfgSym{isTerm: true, term: singleByteSet('-')}, cfgSym{rule: intMag}); err != nil {
		return -1, err
	}
	c.intRule = r
	return r, nil
}

func (c *jsonSchemaCompiler) getNumberRule() (int, error) {
	if c.numRule >= 0 {
		return c.numRule, nil
	}
	intRule, err := c.getIntRule()
	if err != nil {
		return -1, err
	}
	_, digStar, err := c.getDigitsRules()
	if err != nil {
		return -1, err
	}
	var dig, sign, exp byteSet
	dig.addRange('0', '9')
	sign.add('+')
	sign.add('-')
	exp.add('e')
	exp.add('E')

	fracRule, err := c.g.newRule("json_frac")
	if err != nil {
		return -1, err
	}
	if err := c.g.addProd(fracRule); err != nil {
		return -1, err
	}
	if err := c.g.addProd(fracRule, cfgSym{isTerm: true, term: singleByteSet('.')}, cfgSym{isTerm: true, term: dig}, cfgSym{rule: digStar}); err != nil {
		return -1, err
	}

	expRule, err := c.g.newRule("json_exp")
	if err != nil {
		return -1, err
	}
	if err := c.g.addProd(expRule); err != nil {
		return -1, err
	}
	if err := c.g.addProd(expRule, cfgSym{isTerm: true, term: exp}, cfgSym{isTerm: true, term: dig}, cfgSym{rule: digStar}); err != nil {
		return -1, err
	}
	if err := c.g.addProd(expRule, cfgSym{isTerm: true, term: exp}, cfgSym{isTerm: true, term: sign}, cfgSym{isTerm: true, term: dig}, cfgSym{rule: digStar}); err != nil {
		return -1, err
	}

	r, err := c.g.newRule("json_number")
	if err != nil {
		return -1, err
	}
	if err := c.g.addProd(r, cfgSym{rule: intRule}, cfgSym{rule: fracRule}, cfgSym{rule: expRule}); err != nil {
		return -1, err
	}
	c.numRule = r
	return r, nil
}

func (c *jsonSchemaCompiler) getStringCharRule() (int, error) {
	r, err := c.g.namedRule("json_str_char")
	if err != nil {
		return -1, err
	}
	if len(c.g.rules[r].prods) > 0 {
		return r, nil
	}

	var safeASCII byteSet
	safeASCII.addRange(0x20, 0x7F)
	safeASCII[uint8('"')>>6] &^= uint64(1) << (uint8('"') & 63)
	safeASCII[uint8('\\')>>6] &^= uint64(1) << (uint8('\\') & 63)
	if err := c.g.addProd(r, cfgSym{isTerm: true, term: safeASCII}); err != nil {
		return -1, err
	}
	for _, seq := range appendUTF8Sequences(nil, 0x80, utf8.MaxRune) {
		rhs := make([]cfgSym, len(seq))
		for i, br := range seq {
			var bs byteSet
			bs.addRange(br.lo, br.hi)
			rhs[i] = cfgSym{isTerm: true, term: bs}
		}
		if err := c.g.addProd(r, rhs...); err != nil {
			return -1, err
		}
	}

	var esc byteSet
	for _, ch := range []byte{'"', '\\', '/', 'b', 'f', 'n', 'r', 't'} {
		esc.add(ch)
	}
	if err := c.g.addProd(r, cfgSym{isTerm: true, term: singleByteSet('\\')}, cfgSym{isTerm: true, term: esc}); err != nil {
		return -1, err
	}

	var hexSet byteSet
	hexSet.addRange('0', '9')
	hexSet.addRange('a', 'f')
	hexSet.addRange('A', 'F')
	hexSym := cfgSym{isTerm: true, term: hexSet}
	if err := c.g.addProd(r,
		cfgSym{isTerm: true, term: singleByteSet('\\')},
		cfgSym{isTerm: true, term: singleByteSet('u')},
		hexSym, hexSym, hexSym, hexSym,
	); err != nil {
		return -1, err
	}
	return r, nil
}

func (c *jsonSchemaCompiler) getStringRule() (int, error) {
	if c.stringRule >= 0 {
		return c.stringRule, nil
	}
	chRule, err := c.getStringCharRule()
	if err != nil {
		return -1, err
	}
	body, err := c.g.newRule("json_str_body")
	if err != nil {
		return -1, err
	}
	if err := c.g.addProd(body); err != nil {
		return -1, err
	}
	if err := c.g.addProd(body, cfgSym{rule: body}, cfgSym{rule: chRule}); err != nil {
		return -1, err
	}
	r, err := c.g.newRule("json_string")
	if err != nil {
		return -1, err
	}
	q := cfgSym{isTerm: true, term: singleByteSet('"')}
	if err := c.g.addProd(r, q, cfgSym{rule: body}, q); err != nil {
		return -1, err
	}
	c.stringRule = r
	return r, nil
}

func (c *jsonSchemaCompiler) getAnyValueRule() (int, error) {
	if c.anyRule >= 0 {
		return c.anyRule, nil
	}
	r, err := c.g.newRule("json_any")
	if err != nil {
		return -1, err
	}
	c.anyRule = r

	nullR, err := c.getNullRule()
	if err != nil {
		return -1, err
	}
	boolR, err := c.getBoolRule()
	if err != nil {
		return -1, err
	}
	numR, err := c.getNumberRule()
	if err != nil {
		return -1, err
	}
	strR, err := c.getStringRule()
	if err != nil {
		return -1, err
	}
	wsR, err := c.getWSRule()
	if err != nil {
		return -1, err
	}

	arrR, err := c.compileArrayRule(r, 0, -1)
	if err != nil {
		return -1, err
	}

	pairR, err := c.g.newRule("json_any_pair")
	if err != nil {
		return -1, err
	}
	if err := c.g.addProd(pairR,
		cfgSym{rule: strR},
		cfgSym{rule: wsR},
		cfgSym{isTerm: true, term: singleByteSet(':')},
		cfgSym{rule: wsR},
		cfgSym{rule: r},
	); err != nil {
		return -1, err
	}
	pairsTail, err := c.g.newRule("json_any_pairs_tail")
	if err != nil {
		return -1, err
	}
	if err := c.g.addProd(pairsTail); err != nil {
		return -1, err
	}
	if err := c.g.addProd(pairsTail,
		cfgSym{rule: pairsTail},
		cfgSym{rule: wsR},
		cfgSym{isTerm: true, term: singleByteSet(',')},
		cfgSym{rule: wsR},
		cfgSym{rule: pairR},
	); err != nil {
		return -1, err
	}
	objR, err := c.g.newRule("json_any_obj")
	if err != nil {
		return -1, err
	}
	if err := c.g.addProd(objR,
		cfgSym{isTerm: true, term: singleByteSet('{')},
		cfgSym{rule: wsR},
		cfgSym{isTerm: true, term: singleByteSet('}')},
	); err != nil {
		return -1, err
	}
	if err := c.g.addProd(objR,
		cfgSym{isTerm: true, term: singleByteSet('{')},
		cfgSym{rule: wsR},
		cfgSym{rule: pairR},
		cfgSym{rule: pairsTail},
		cfgSym{rule: wsR},
		cfgSym{isTerm: true, term: singleByteSet('}')},
	); err != nil {
		return -1, err
	}

	for _, alt := range []int{nullR, boolR, numR, strR, arrR, objR} {
		if err := c.g.addProd(r, cfgSym{rule: alt}); err != nil {
			return -1, err
		}
	}
	return r, nil
}

func decodeExactJSONObject(raw []byte) (map[string]json.RawMessage, error) {
	dec := json.NewDecoder(bytes.NewReader(raw))
	tok, err := dec.Token()
	if err != nil || tok != json.Delim('{') {
		return nil, fmt.Errorf("%w: schema node must be a JSON object or boolean", ErrInvalidGrammar)
	}
	out := make(map[string]json.RawMessage)
	for dec.More() {
		ktok, err := dec.Token()
		key, ok := ktok.(string)
		if err != nil || !ok {
			return nil, fmt.Errorf("%w: invalid object key", ErrInvalidGrammar)
		}
		if _, dup := out[key]; dup {
			return nil, fmt.Errorf("%w: duplicate key %q in schema", ErrInvalidGrammar, key)
		}
		var val json.RawMessage
		if err := dec.Decode(&val); err != nil {
			return nil, fmt.Errorf("%w: invalid value for key %q: %v", ErrInvalidGrammar, key, err)
		}
		out[key] = bytes.TrimSpace(val)
	}
	tok, err = dec.Token()
	if err != nil || tok != json.Delim('}') {
		return nil, fmt.Errorf("%w: malformed JSON object", ErrInvalidGrammar)
	}
	if _, err := dec.Token(); err != io.EOF {
		return nil, fmt.Errorf("%w: trailing JSON content", ErrInvalidGrammar)
	}
	return out, nil
}

func resolveJSONPointer(root json.RawMessage, ref string) (json.RawMessage, error) {
	if ref == "#" {
		return root, nil
	}
	if !strings.HasPrefix(ref, "#/") {
		return nil, fmt.Errorf("%w: external or non-pointer $ref %q is not supported", ErrUnsupportedGrammar, ref)
	}
	parts := strings.Split(ref[2:], "/")
	cur := bytes.TrimSpace(root)
	for _, rawPart := range parts {
		part := strings.ReplaceAll(strings.ReplaceAll(rawPart, "~1", "/"), "~0", "~")
		if len(cur) == 0 {
			return nil, fmt.Errorf("%w: unresolved $ref %q", ErrInvalidGrammar, ref)
		}
		switch cur[0] {
		case '{':
			obj, err := decodeExactJSONObject(cur)
			if err != nil {
				return nil, err
			}
			next, ok := obj[part]
			if !ok {
				return nil, fmt.Errorf("%w: $ref %q target not found", ErrInvalidGrammar, ref)
			}
			cur = next
		case '[':
			var arr []json.RawMessage
			if err := json.Unmarshal(cur, &arr); err != nil {
				return nil, fmt.Errorf("%w: invalid array during $ref %q lookup", ErrInvalidGrammar, ref)
			}
			idx, err := strconv.Atoi(part)
			if err != nil || idx < 0 || idx >= len(arr) {
				return nil, fmt.Errorf("%w: $ref %q index %q out of range", ErrInvalidGrammar, ref, part)
			}
			cur = bytes.TrimSpace(arr[idx])
		default:
			return nil, fmt.Errorf("%w: $ref %q traverses non-container", ErrInvalidGrammar, ref)
		}
	}
	return cur, nil
}

func isSchemaAnnotationKey(k string) bool {
	switch k {
	case "$schema", "$id", "$comment", "$vocabulary", "$anchor",
		"title", "description", "default", "examples",
		"readOnly", "writeOnly", "deprecated",
		"$defs", "definitions":
		return true
	default:
		return false
	}
}

func (c *jsonSchemaCompiler) compileNode(raw json.RawMessage, depth int) (int, error) {
	if depth > maxGrammarSchemaDepth {
		return -1, fmt.Errorf("%w: schema nesting exceeds depth %d", ErrUnsupportedGrammar, maxGrammarSchemaDepth)
	}
	trimmed := bytes.TrimSpace(raw)
	if bytes.Equal(trimmed, []byte("true")) {
		return c.getAnyValueRule()
	}
	if bytes.Equal(trimmed, []byte("false")) {
		return -1, fmt.Errorf("%w: false schema is unsatisfiable", ErrInvalidGrammar)
	}
	if len(trimmed) == 0 || trimmed[0] != '{' {
		return -1, fmt.Errorf("%w: schema must be an object or boolean", ErrInvalidGrammar)
	}

	obj, err := decodeExactJSONObject(trimmed)
	if err != nil {
		return -1, err
	}

	for k := range obj {
		if isSchemaAnnotationKey(k) {
			continue
		}
		switch k {
		case "$ref", "type", "const", "enum", "anyOf", "oneOf", "allOf",
			"properties", "required", "additionalProperties",
			"items", "prefixItems", "minItems", "maxItems",
			"minLength", "maxLength", "pattern":
		default:
			return -1, fmt.Errorf("%w: JSON Schema keyword %q", ErrUnsupportedGrammar, k)
		}
	}

	if refRaw, hasRef := obj["$ref"]; hasRef {
		for k := range obj {
			if k != "$ref" && !isSchemaAnnotationKey(k) {
				return -1, fmt.Errorf("%w: $ref with sibling constraining keyword %q", ErrUnsupportedGrammar, k)
			}
		}
		var ref string
		if err := json.Unmarshal(refRaw, &ref); err != nil || ref == "" {
			return -1, fmt.Errorf("%w: invalid $ref value", ErrInvalidGrammar)
		}
		if rid, ok := c.refRules[ref]; ok {
			return rid, nil
		}
		target, err := resolveJSONPointer(c.rootRaw, ref)
		if err != nil {
			return -1, err
		}
		rid, err := c.g.newRule("ref_" + ref)
		if err != nil {
			return -1, err
		}
		c.refRules[ref] = rid
		targetRule, err := c.compileNode(target, depth+1)
		if err != nil {
			return -1, err
		}
		if err := c.g.addProd(rid, cfgSym{rule: targetRule}); err != nil {
			return -1, err
		}
		return rid, nil
	}

	if allRaw, hasAll := obj["allOf"]; hasAll {
		for k := range obj {
			if k != "allOf" && !isSchemaAnnotationKey(k) {
				return -1, fmt.Errorf("%w: allOf with sibling keyword %q", ErrUnsupportedGrammar, k)
			}
		}
		var subs []json.RawMessage
		if err := json.Unmarshal(allRaw, &subs); err != nil || len(subs) == 0 {
			return -1, fmt.Errorf("%w: invalid allOf", ErrInvalidGrammar)
		}
		if len(subs) > 1 {
			return -1, fmt.Errorf("%w: multi-branch allOf intersection is not supported", ErrUnsupportedGrammar)
		}
		return c.compileNode(subs[0], depth+1)
	}

	for _, comb := range []string{"anyOf", "oneOf"} {
		if combRaw, ok := obj[comb]; ok {
			for k := range obj {
				if k != comb && !isSchemaAnnotationKey(k) {
					return -1, fmt.Errorf("%w: %s with sibling constraining keyword %q", ErrUnsupportedGrammar, comb, k)
				}
			}
			var subs []json.RawMessage
			if err := json.Unmarshal(combRaw, &subs); err != nil || len(subs) == 0 {
				return -1, fmt.Errorf("%w: invalid %s array", ErrInvalidGrammar, comb)
			}
			r, err := c.g.newRule(comb)
			if err != nil {
				return -1, err
			}
			for _, sub := range subs {
				sr, err := c.compileNode(sub, depth+1)
				if err != nil {
					return -1, err
				}
				if err := c.g.addProd(r, cfgSym{rule: sr}); err != nil {
					return -1, err
				}
			}
			return r, nil
		}
	}

	if constRaw, hasConst := obj["const"]; hasConst {
		for k := range obj {
			if k != "const" && k != "type" && !isSchemaAnnotationKey(k) {
				return -1, fmt.Errorf("%w: const with sibling keyword %q", ErrUnsupportedGrammar, k)
			}
		}
		return c.compileLiteralValues([]json.RawMessage{constRaw}, obj["type"])
	}

	if enumRaw, hasEnum := obj["enum"]; hasEnum {
		for k := range obj {
			if k != "enum" && k != "type" && !isSchemaAnnotationKey(k) {
				return -1, fmt.Errorf("%w: enum with sibling keyword %q", ErrUnsupportedGrammar, k)
			}
		}
		var vals []json.RawMessage
		if err := json.Unmarshal(enumRaw, &vals); err != nil || len(vals) == 0 {
			return -1, fmt.Errorf("%w: enum must be a non-empty array", ErrInvalidGrammar)
		}
		return c.compileLiteralValues(vals, obj["type"])
	}

	types, hasType, err := parseSchemaTypes(obj)
	if err != nil {
		return -1, err
	}
	if !hasType {
		switch {
		case hasAnyKey(obj, "properties", "required", "additionalProperties"):
			return c.compileObjectSchema(obj, depth)
		case hasAnyKey(obj, "items", "prefixItems", "minItems", "maxItems"):
			return c.compileArraySchema(obj, depth)
		case hasAnyKey(obj, "pattern", "minLength", "maxLength"):
			return c.compileStringSchema(obj)
		default:
			return c.getAnyValueRule()
		}
	}

	if len(types) == 1 {
		return c.compileTypedSchema(types[0], obj, depth)
	}
	r, err := c.g.newRule("type_union")
	if err != nil {
		return -1, err
	}
	for _, typ := range types {
		subR, err := c.compileTypedSchema(typ, obj, depth)
		if err != nil {
			return -1, err
		}
		if err := c.g.addProd(r, cfgSym{rule: subR}); err != nil {
			return -1, err
		}
	}
	return r, nil
}

func hasAnyKey(m map[string]json.RawMessage, keys ...string) bool {
	for _, k := range keys {
		if _, ok := m[k]; ok {
			return true
		}
	}
	return false
}

func parseSchemaTypes(obj map[string]json.RawMessage) ([]string, bool, error) {
	raw, ok := obj["type"]
	if !ok {
		return nil, false, nil
	}
	var single string
	if err := json.Unmarshal(raw, &single); err == nil {
		if err := validateSchemaTypeName(single); err != nil {
			return nil, false, err
		}
		return []string{single}, true, nil
	}
	var multi []string
	if err := json.Unmarshal(raw, &multi); err == nil && len(multi) > 0 {
		seen := make(map[string]bool, len(multi))
		out := make([]string, 0, len(multi))
		for _, typ := range multi {
			if err := validateSchemaTypeName(typ); err != nil {
				return nil, false, err
			}
			if !seen[typ] {
				seen[typ] = true
				out = append(out, typ)
			}
		}
		return out, true, nil
	}
	return nil, false, fmt.Errorf("%w: invalid type keyword", ErrInvalidGrammar)
}

func validateSchemaTypeName(typ string) error {
	switch typ {
	case "object", "array", "string", "integer", "number", "boolean", "null":
		return nil
	default:
		return fmt.Errorf("%w: unsupported JSON Schema type %q", ErrUnsupportedGrammar, typ)
	}
}

func (c *jsonSchemaCompiler) compileTypedSchema(typ string, obj map[string]json.RawMessage, depth int) (int, error) {
	switch typ {
	case "null":
		return c.getNullRule()
	case "boolean":
		return c.getBoolRule()
	case "integer":
		return c.getIntRule()
	case "number":
		return c.getNumberRule()
	case "string":
		return c.compileStringSchema(obj)
	case "array":
		return c.compileArraySchema(obj, depth)
	case "object":
		return c.compileObjectSchema(obj, depth)
	default:
		return -1, fmt.Errorf("%w: unsupported JSON Schema type %q", ErrUnsupportedGrammar, typ)
	}
}

func (c *jsonSchemaCompiler) compileLiteralValues(rawVals []json.RawMessage, typeRaw json.RawMessage) (int, error) {
	var allowedTypes map[string]bool
	if len(typeRaw) > 0 {
		types, _, err := parseSchemaTypes(map[string]json.RawMessage{"type": typeRaw})
		if err != nil {
			return -1, err
		}
		allowedTypes = make(map[string]bool, len(types))
		for _, t := range types {
			allowedTypes[t] = true
		}
	}

	r, err := c.g.newRule("json_literals")
	if err != nil {
		return -1, err
	}
	seen := make(map[string]bool, len(rawVals))
	matched := 0
	for _, rawVal := range rawVals {
		lit, kind, err := canonicalJSONLiteral(rawVal)
		if err != nil {
			return -1, err
		}
		if allowedTypes != nil && !matchesJSONType(kind, rawVal, allowedTypes) {
			continue
		}
		if seen[lit] {
			continue
		}
		seen[lit] = true
		matched++
		if err := c.g.addLiteralProd(r, []byte(lit)); err != nil {
			return -1, err
		}
	}
	if matched == 0 {
		return -1, fmt.Errorf("%w: enum/const has no values satisfying type constraint", ErrInvalidGrammar)
	}
	return r, nil
}

func canonicalJSONLiteral(raw json.RawMessage) (string, string, error) {
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.UseNumber()
	var v any
	if err := dec.Decode(&v); err != nil {
		return "", "", fmt.Errorf("%w: invalid enum/const literal: %v", ErrInvalidGrammar, err)
	}
	if _, err := dec.Token(); err != io.EOF {
		return "", "", fmt.Errorf("%w: trailing token in enum/const literal", ErrInvalidGrammar)
	}
	switch x := v.(type) {
	case nil:
		return "null", "null", nil
	case bool:
		if x {
			return "true", "boolean", nil
		}
		return "false", "boolean", nil
	case string:
		b, err := json.Marshal(x)
		if err != nil {
			return "", "", err
		}
		return string(b), "string", nil
	case json.Number:
		return x.String(), "number", nil
	default:
		var buf bytes.Buffer
		if err := json.Compact(&buf, raw); err != nil {
			return "", "", fmt.Errorf("%w: invalid literal: %v", ErrInvalidGrammar, err)
		}
		s := buf.String()
		if strings.HasPrefix(s, "{") {
			return s, "object", nil
		}
		return s, "array", nil
	}
}

func matchesJSONType(kind string, raw json.RawMessage, allowed map[string]bool) bool {
	if allowed[kind] {
		return true
	}
	if kind == "number" && allowed["integer"] {
		trimmed := bytes.TrimSpace(raw)
		return !bytes.ContainsAny(trimmed, ".eE")
	}
	return false
}

func (c *jsonSchemaCompiler) compileStringSchema(obj map[string]json.RawMessage) (int, error) {
	if patRaw, hasPat := obj["pattern"]; hasPat {
		if _, hasMin := obj["minLength"]; hasMin {
			return -1, fmt.Errorf("%w: combining pattern with minLength/maxLength is not supported", ErrUnsupportedGrammar)
		}
		if _, hasMax := obj["maxLength"]; hasMax {
			return -1, fmt.Errorf("%w: combining pattern with minLength/maxLength is not supported", ErrUnsupportedGrammar)
		}
		var pat string
		if err := json.Unmarshal(patRaw, &pat); err != nil {
			return -1, fmt.Errorf("%w: invalid string pattern", ErrInvalidGrammar)
		}
		if len(pat) > maxGrammarRegexBytes {
			return -1, fmt.Errorf("%w: string pattern exceeds %d bytes", ErrUnsupportedGrammar, maxGrammarRegexBytes)
		}
		re, err := syntax.Parse(pat, syntax.Perl)
		if err != nil {
			return -1, fmt.Errorf("%w: invalid string pattern: %v", ErrInvalidGrammar, err)
		}
		anyChar := &syntax.Regexp{Op: syntax.OpAnyChar}
		anyStar := &syntax.Regexp{Op: syntax.OpStar, Sub: []*syntax.Regexp{anyChar}}
		wrapped := &syntax.Regexp{
			Op:  syntax.OpConcat,
			Sub: []*syntax.Regexp{anyStar, re, anyStar},
		}
		dfa, err := compileRegexSyntaxDFA(wrapped)
		if err != nil {
			return -1, err
		}
		for q := range dfa.trans {
			for b := 0; b < 256; b++ {
				if dfa.trans[q][b] < 0 {
					continue
				}
				if _, isEsc := jsonEscapeForByte(byte(b)); isEsc {
					continue
				}
				if b < 0x20 {
					dfa.trans[q][b] = -1
				}
			}
		}
		dfa = trimByteDFA(dfa)
		bodyRule, err := c.g.addDFALeftLinear("json_pat_body", dfa, true)
		if err != nil {
			return -1, err
		}
		r, err := c.g.newRule("json_pattern_string")
		if err != nil {
			return -1, err
		}
		q := cfgSym{isTerm: true, term: singleByteSet('"')}
		if err := c.g.addProd(r, q, cfgSym{rule: bodyRule}, q); err != nil {
			return -1, err
		}
		return r, nil
	}

	minLen, hasMin, err := parseNonNegBound(obj, "minLength", maxGrammarStringBound)
	if err != nil {
		return -1, err
	}
	maxLen, hasMax, err := parseNonNegBound(obj, "maxLength", maxGrammarStringBound)
	if err != nil {
		return -1, err
	}
	if !hasMin && !hasMax {
		return c.getStringRule()
	}
	if hasMax && minLen > maxLen {
		return -1, fmt.Errorf("%w: minLength %d > maxLength %d", ErrInvalidGrammar, minLen, maxLen)
	}
	chRule, err := c.getStringCharRule()
	if err != nil {
		return -1, err
	}
	optChar, err := c.g.newRule("json_str_opt_char")
	if err != nil {
		return -1, err
	}
	if len(c.g.rules[optChar].prods) == 0 {
		if err := c.g.addProd(optChar); err != nil {
			return -1, err
		}
		if err := c.g.addProd(optChar, cfgSym{rule: chRule}); err != nil {
			return -1, err
		}
	}

	r, err := c.g.newRule("json_bounded_string")
	if err != nil {
		return -1, err
	}
	q := cfgSym{isTerm: true, term: singleByteSet('"')}
	rhs := make([]cfgSym, 0, minLen+maxLen+4)
	rhs = append(rhs, q)
	for i := 0; i < minLen; i++ {
		rhs = append(rhs, cfgSym{rule: chRule})
	}
	if hasMax {
		for i := minLen; i < maxLen; i++ {
			rhs = append(rhs, cfgSym{rule: optChar})
		}
	} else {
		body, err := c.g.newRule("json_str_tail_body")
		if err != nil {
			return -1, err
		}
		if err := c.g.addProd(body); err != nil {
			return -1, err
		}
		if err := c.g.addProd(body, cfgSym{rule: body}, cfgSym{rule: chRule}); err != nil {
			return -1, err
		}
		rhs = append(rhs, cfgSym{rule: body})
	}
	rhs = append(rhs, q)
	if err := c.g.addProd(r, rhs...); err != nil {
		return -1, err
	}
	return r, nil
}

func parseNonNegBound(obj map[string]json.RawMessage, key string, limit int) (int, bool, error) {
	raw, ok := obj[key]
	if !ok {
		return 0, false, nil
	}
	var val int
	if err := json.Unmarshal(raw, &val); err != nil || val < 0 {
		return 0, false, fmt.Errorf("%w: invalid %s", ErrInvalidGrammar, key)
	}
	if val > limit {
		return 0, false, fmt.Errorf("%w: %s %d exceeds limit %d", ErrUnsupportedGrammar, key, val, limit)
	}
	return val, true, nil
}

func (c *jsonSchemaCompiler) compileArraySchema(obj map[string]json.RawMessage, depth int) (int, error) {
	minItems, _, err := parseNonNegBound(obj, "minItems", maxGrammarArrayBound)
	if err != nil {
		return -1, err
	}
	maxItems, hasMax, err := parseNonNegBound(obj, "maxItems", maxGrammarArrayBound)
	if err != nil {
		return -1, err
	}
	if !hasMax {
		maxItems = -1
	} else if minItems > maxItems {
		return -1, fmt.Errorf("%w: minItems %d > maxItems %d", ErrInvalidGrammar, minItems, maxItems)
	}

	if prefixRaw, hasPrefix := obj["prefixItems"]; hasPrefix {
		if _, hasItems := obj["items"]; hasItems {
			return -1, fmt.Errorf("%w: combining prefixItems with items is not supported", ErrUnsupportedGrammar)
		}
		var tupleSchemas []json.RawMessage
		if err := json.Unmarshal(prefixRaw, &tupleSchemas); err != nil {
			return -1, fmt.Errorf("%w: invalid prefixItems", ErrInvalidGrammar)
		}
		elemRules := make([]int, len(tupleSchemas))
		for i, s := range tupleSchemas {
			er, err := c.compileNode(s, depth+1)
			if err != nil {
				return -1, err
			}
			elemRules[i] = er
		}
		return c.compileTupleArrayRule(elemRules, minItems, maxItems)
	}

	var itemRule int
	if itemsRaw, hasItems := obj["items"]; hasItems {
		itemRule, err = c.compileNode(itemsRaw, depth+1)
		if err != nil {
			return -1, err
		}
	} else {
		itemRule, err = c.getAnyValueRule()
		if err != nil {
			return -1, err
		}
	}
	return c.compileArrayRule(itemRule, minItems, maxItems)
}

func (c *jsonSchemaCompiler) compileTupleArrayRule(elemRules []int, minItems, maxItems int) (int, error) {
	if maxItems >= 0 && maxItems < len(elemRules) {
		elemRules = elemRules[:maxItems]
	}
	if minItems > len(elemRules) {
		return -1, fmt.Errorf("%w: minItems %d exceeds prefixItems length %d", ErrInvalidGrammar, minItems, len(elemRules))
	}
	wsR, err := c.getWSRule()
	if err != nil {
		return -1, err
	}
	arrR, err := c.g.newRule("json_tuple_array")
	if err != nil {
		return -1, err
	}
	maxCount := len(elemRules)
	for n := minItems; n <= maxCount; n++ {
		if n == 0 {
			if err := c.g.addProd(arrR,
				cfgSym{isTerm: true, term: singleByteSet('[')},
				cfgSym{rule: wsR},
				cfgSym{isTerm: true, term: singleByteSet(']')},
			); err != nil {
				return -1, err
			}
			continue
		}
		rhs := []cfgSym{{isTerm: true, term: singleByteSet('[')}, {rule: wsR}}
		for i := 0; i < n; i++ {
			if i > 0 {
				rhs = append(rhs,
					cfgSym{rule: wsR},
					cfgSym{isTerm: true, term: singleByteSet(',')},
					cfgSym{rule: wsR},
				)
			}
			rhs = append(rhs, cfgSym{rule: elemRules[i]})
		}
		rhs = append(rhs, cfgSym{rule: wsR}, cfgSym{isTerm: true, term: singleByteSet(']')})
		if err := c.g.addProd(arrR, rhs...); err != nil {
			return -1, err
		}
	}
	return arrR, nil
}

func (c *jsonSchemaCompiler) compileArrayRule(itemRule, minItems, maxItems int) (int, error) {
	wsR, err := c.getWSRule()
	if err != nil {
		return -1, err
	}
	arrR, err := c.g.newRule("json_array")
	if err != nil {
		return -1, err
	}
	if maxItems == 0 {
		if err := c.g.addProd(arrR,
			cfgSym{isTerm: true, term: singleByteSet('[')},
			cfgSym{rule: wsR},
			cfgSym{isTerm: true, term: singleByteSet(']')},
		); err != nil {
			return -1, err
		}
		return arrR, nil
	}

	if maxItems >= 0 {
		for n := minItems; n <= maxItems; n++ {
			if n == 0 {
				if err := c.g.addProd(arrR,
					cfgSym{isTerm: true, term: singleByteSet('[')},
					cfgSym{rule: wsR},
					cfgSym{isTerm: true, term: singleByteSet(']')},
				); err != nil {
					return -1, err
				}
				continue
			}
			rhs := []cfgSym{{isTerm: true, term: singleByteSet('[')}, {rule: wsR}}
			for i := 0; i < n; i++ {
				if i > 0 {
					rhs = append(rhs,
						cfgSym{rule: wsR},
						cfgSym{isTerm: true, term: singleByteSet(',')},
						cfgSym{rule: wsR},
					)
				}
				rhs = append(rhs, cfgSym{rule: itemRule})
			}
			rhs = append(rhs, cfgSym{rule: wsR}, cfgSym{isTerm: true, term: singleByteSet(']')})
			if err := c.g.addProd(arrR, rhs...); err != nil {
				return -1, err
			}
		}
		return arrR, nil
	}

	c.seqCounter++
	tailR, err := c.g.newRule(fmt.Sprintf("json_arr_tail_%d", c.seqCounter))
	if err != nil {
		return -1, err
	}
	if err := c.g.addProd(tailR); err != nil {
		return -1, err
	}
	if err := c.g.addProd(tailR,
		cfgSym{rule: tailR},
		cfgSym{rule: wsR},
		cfgSym{isTerm: true, term: singleByteSet(',')},
		cfgSym{rule: wsR},
		cfgSym{rule: itemRule},
	); err != nil {
		return -1, err
	}

	if minItems == 0 {
		if err := c.g.addProd(arrR,
			cfgSym{isTerm: true, term: singleByteSet('[')},
			cfgSym{rule: wsR},
			cfgSym{isTerm: true, term: singleByteSet(']')},
		); err != nil {
			return -1, err
		}
		if err := c.g.addProd(arrR,
			cfgSym{isTerm: true, term: singleByteSet('[')},
			cfgSym{rule: wsR},
			cfgSym{rule: itemRule},
			cfgSym{rule: tailR},
			cfgSym{rule: wsR},
			cfgSym{isTerm: true, term: singleByteSet(']')},
		); err != nil {
			return -1, err
		}
		return arrR, nil
	}

	rhs := []cfgSym{{isTerm: true, term: singleByteSet('[')}, {rule: wsR}}
	for i := 0; i < minItems; i++ {
		if i > 0 {
			rhs = append(rhs,
				cfgSym{rule: wsR},
				cfgSym{isTerm: true, term: singleByteSet(',')},
				cfgSym{rule: wsR},
			)
		}
		rhs = append(rhs, cfgSym{rule: itemRule})
	}
	rhs = append(rhs, cfgSym{rule: tailR}, cfgSym{rule: wsR}, cfgSym{isTerm: true, term: singleByteSet(']')})
	if err := c.g.addProd(arrR, rhs...); err != nil {
		return -1, err
	}
	return arrR, nil
}

type compiledObjectProp struct {
	keyLit []byte
	valR   int
	req    bool
}

func (c *jsonSchemaCompiler) parseObjectSchemaProps(obj map[string]json.RawMessage, depth int) ([]compiledObjectProp, bool, int, error) {
	var props map[string]json.RawMessage
	var err error
	if propsRaw, ok := obj["properties"]; ok {
		if !bytes.Equal(bytes.TrimSpace(propsRaw), []byte("null")) {
			props, err = decodeExactJSONObject(propsRaw)
			if err != nil {
				return nil, false, -1, fmt.Errorf("%w: properties must be an object", ErrInvalidGrammar)
			}
		}
	}

	reqSet := make(map[string]bool)
	if reqRaw, ok := obj["required"]; ok {
		var reqList []string
		if err := json.Unmarshal(reqRaw, &reqList); err != nil {
			return nil, false, -1, fmt.Errorf("%w: required must be an array of strings", ErrInvalidGrammar)
		}
		for _, name := range reqList {
			reqSet[name] = true
		}
	}

	allowExtra := !c.opts.StrictAdditionalProperties
	extraValRule := -1
	if addRaw, ok := obj["additionalProperties"]; ok {
		trimmedAdd := bytes.TrimSpace(addRaw)
		switch {
		case bytes.Equal(trimmedAdd, []byte("false")):
			allowExtra = false
		case bytes.Equal(trimmedAdd, []byte("true")):
			allowExtra = true
			extraValRule, err = c.getAnyValueRule()
		default:
			allowExtra = true
			extraValRule, err = c.compileNode(trimmedAdd, depth+1)
		}
		if err != nil {
			return nil, false, -1, err
		}
	} else if allowExtra {
		extraValRule, err = c.getAnyValueRule()
		if err != nil {
			return nil, false, -1, err
		}
	}

	for reqName := range reqSet {
		if _, declared := props[reqName]; !declared {
			if !allowExtra {
				return nil, false, -1, fmt.Errorf("%w: required property %q not declared when additionalProperties is false", ErrInvalidGrammar, reqName)
			}
			if props == nil {
				props = make(map[string]json.RawMessage)
			}
			if addRaw, hasAdd := obj["additionalProperties"]; hasAdd && !bytes.Equal(bytes.TrimSpace(addRaw), []byte("true")) {
				props[reqName] = addRaw
			} else {
				props[reqName] = json.RawMessage("true")
			}
		}
	}

	names := make([]string, 0, len(props))
	for name := range props {
		names = append(names, name)
	}
	slices.Sort(names)

	cProps := make([]compiledObjectProp, len(names))
	for i, name := range names {
		valR, err := c.compileNode(props[name], depth+1)
		if err != nil {
			return nil, false, -1, err
		}
		keyBytes, err := json.Marshal(name)
		if err != nil {
			return nil, false, -1, err
		}
		cProps[i] = compiledObjectProp{keyLit: keyBytes, valR: valR, req: reqSet[name]}
	}
	return cProps, allowExtra, extraValRule, nil
}

func (c *jsonSchemaCompiler) buildObjectExtraPairRule(seqID, wsR, extraValRule int) (int, error) {
	strR, err := c.getStringRule()
	if err != nil {
		return -1, err
	}
	extraPairRule, err := c.g.newRule(fmt.Sprintf("json_extra_pair_%d", seqID))
	if err != nil {
		return -1, err
	}
	if err := c.g.addProd(extraPairRule,
		cfgSym{rule: strR},
		cfgSym{rule: wsR},
		cfgSym{isTerm: true, term: singleByteSet(':')},
		cfgSym{rule: wsR},
		cfgSym{rule: extraValRule},
	); err != nil {
		return -1, err
	}
	return extraPairRule, nil
}

func (c *jsonSchemaCompiler) addObjectTailRules(seqID, wsR int, cProps []compiledObjectProp, allowExtra bool, extraPairRule int) (int, error) {
	n := len(cProps)
	tailFalse := make([]int, n+1)
	tailTrue := make([]int, n+1)
	for i := 0; i <= n; i++ {
		tf, err := c.g.newRule(fmt.Sprintf("json_obj_%d_t0_%d", seqID, i))
		if err != nil {
			return -1, err
		}
		tt, err := c.g.newRule(fmt.Sprintf("json_obj_%d_t1_%d", seqID, i))
		if err != nil {
			return -1, err
		}
		tailFalse[i] = tf
		tailTrue[i] = tt
	}

	if err := c.g.addProd(tailFalse[n], cfgSym{isTerm: true, term: singleByteSet('}')}); err != nil {
		return -1, err
	}
	if err := c.g.addProd(tailTrue[n], cfgSym{rule: wsR}, cfgSym{isTerm: true, term: singleByteSet('}')}); err != nil {
		return -1, err
	}
	if allowExtra {
		if err := c.g.addProd(tailFalse[n], cfgSym{rule: extraPairRule}, cfgSym{rule: tailTrue[n]}); err != nil {
			return -1, err
		}
		if err := c.g.addProd(tailTrue[n],
			cfgSym{rule: wsR},
			cfgSym{isTerm: true, term: singleByteSet(',')},
			cfgSym{rule: wsR},
			cfgSym{rule: extraPairRule},
			cfgSym{rule: tailTrue[n]},
		); err != nil {
			return -1, err
		}
	}

	for i := n - 1; i >= 0; i-- {
		prop := cProps[i]
		keySyms := make([]cfgSym, len(prop.keyLit))
		for bi, ch := range prop.keyLit {
			keySyms[bi] = cfgSym{isTerm: true, term: singleByteSet(ch)}
		}
		rhs0 := append(append([]cfgSym(nil), keySyms...),
			cfgSym{rule: wsR},
			cfgSym{isTerm: true, term: singleByteSet(':')},
			cfgSym{rule: wsR},
			cfgSym{rule: prop.valR},
			cfgSym{rule: tailTrue[i+1]},
		)
		if err := c.g.addProd(tailFalse[i], rhs0...); err != nil {
			return -1, err
		}
		rhs1 := append([]cfgSym{
			{rule: wsR},
			{isTerm: true, term: singleByteSet(',')},
			{rule: wsR},
		}, rhs0...)
		if err := c.g.addProd(tailTrue[i], rhs1...); err != nil {
			return -1, err
		}
		if !prop.req {
			if err := c.g.addProd(tailFalse[i], cfgSym{rule: tailFalse[i+1]}); err != nil {
				return -1, err
			}
			if err := c.g.addProd(tailTrue[i], cfgSym{rule: tailTrue[i+1]}); err != nil {
				return -1, err
			}
		}
	}
	return tailFalse[0], nil
}

func (c *jsonSchemaCompiler) compileObjectSchema(obj map[string]json.RawMessage, depth int) (int, error) {
	wsR, err := c.getWSRule()
	if err != nil {
		return -1, err
	}
	cProps, allowExtra, extraValRule, err := c.parseObjectSchemaProps(obj, depth)
	if err != nil {
		return -1, err
	}
	c.seqCounter++
	seqID := c.seqCounter

	var extraPairRule int
	if allowExtra {
		extraPairRule, err = c.buildObjectExtraPairRule(seqID, wsR, extraValRule)
		if err != nil {
			return -1, err
		}
	}
	headTail, err := c.addObjectTailRules(seqID, wsR, cProps, allowExtra, extraPairRule)
	if err != nil {
		return -1, err
	}
	objR, err := c.g.newRule(fmt.Sprintf("json_object_%d", seqID))
	if err != nil {
		return -1, err
	}
	if err := c.g.addProd(objR,
		cfgSym{isTerm: true, term: singleByteSet('{')},
		cfgSym{rule: wsR},
		cfgSym{rule: headTail},
	); err != nil {
		return -1, err
	}
	return objR, nil
}
