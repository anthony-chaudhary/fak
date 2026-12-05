package vdso

import (
	"context"
	"encoding/json"
	"strconv"

	"github.com/anthony-chaudhary/fak/internal/abi"
)

var Default = New(DefaultCacheSize)

func init() {
	Default.RegisterPure("calculate", calcSum)
	Default.RegisterStatic("list_all_airports", []byte(`{"airports":["SFO","JFK","LAX","ORD","SEA","BOS","ATL","DFW"]}`))

	registerFastPaths()
	abi.RegisterEmitter(Default)
	abi.RegisterCapability("vdso.v1")
}

func registerFastPaths() {
	abi.RegisterFastPath(1, tier{Default, 1})
	abi.RegisterFastPath(3, tier{Default, 3})
}

func EnsureRegistered() {
	registered := false
	for _, fp := range abi.FastPaths() {
		if fp == abi.FastPath(tier{Default, 1}) {
			registered = true
			break
		}
	}
	if !registered {
		registerFastPaths()
	}
	for _, e := range abi.Emitters() {
		if e == abi.Emitter(Default) {
			return
		}
	}
	abi.RegisterEmitter(Default)
}

type tier struct {
	v *VDSO
	n int
}

func (t tier) Caps() []abi.Capability { return t.v.Caps() }
func (t tier) Lookup(ctx context.Context, c *abi.ToolCall) (*abi.Result, bool) {
	if t.n != 1 {
		return nil, false
	}
	return t.v.Lookup(ctx, c)
}

func calcSum(args []byte) ([]byte, bool) {
	var in struct {
		A float64 `json:"a"`
		B float64 `json:"b"`
	}
	if err := json.Unmarshal(args, &in); err != nil {
		return nil, false
	}
	return []byte(`{"sum":` + strconv.FormatFloat(in.A+in.B, 'g', -1, 64) + `}`), true
}
