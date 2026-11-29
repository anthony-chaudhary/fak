package gateway

import (
	"fmt"
	"regexp"
	"strings"
)

// ConditionOp is a supported conditional routing operator.
type ConditionOp string

const (
	OpEq    ConditionOp = "$eq"
	OpNe    ConditionOp = "$ne"
	OpIn    ConditionOp = "$in"
	OpNin   ConditionOp = "$nin"
	OpGt    ConditionOp = "$gt"
	OpGte   ConditionOp = "$gte"
	OpLt    ConditionOp = "$lt"
	OpLte   ConditionOp = "$lte"
	OpRegex ConditionOp = "$regex"
)

// RoutePredicate is a single field comparison or logical combinator.
type RoutePredicate struct {
	Field string           `json:"field,omitempty"`
	Op    ConditionOp      `json:"op,omitempty"`
	Value any              `json:"value,omitempty"`
	And   []RoutePredicate `json:"and,omitempty"`
	Or    []RoutePredicate `json:"or,omitempty"`
}

// ConditionalRoute maps a predicate to a target identifier.
type ConditionalRoute struct {
	Name      string         `json:"name"`
	TargetID  string         `json:"target_id"`
	Predicate RoutePredicate `json:"predicate"`
}

// RouteContext supplies request attributes for conditional routing evaluation.
type RouteContext struct {
	URL      string
	Metadata map[string]any
	Params   map[string]any
}

// SelectConditionalRoute returns the first matching ConditionalRoute's TargetID,
// or fallbackTarget if no route matches.
func SelectConditionalRoute(ctx RouteContext, routes []ConditionalRoute, fallbackTarget string) (string, string, error) {
	for _, r := range routes {
		ok, err := evalPredicate(ctx, r.Predicate)
		if err != nil {
			return "", "", fmt.Errorf("gateway: route %q: %w", r.Name, err)
		}
		if ok {
			return r.TargetID, r.Name, nil
		}
	}
	return fallbackTarget, "", nil
}

func evalPredicate(ctx RouteContext, p RoutePredicate) (bool, error) {
	if len(p.And) > 0 {
		for _, sub := range p.And {
			ok, err := evalPredicate(ctx, sub)
			if err != nil || !ok {
				return false, err
			}
		}
		return true, nil
	}
	if len(p.Or) > 0 {
		for _, sub := range p.Or {
			ok, err := evalPredicate(ctx, sub)
			if err != nil {
				return false, err
			}
			if ok {
				return true, nil
			}
		}
		return false, nil
	}

	actual, exists := lookupRouteField(ctx, p.Field)
	if !exists {
		return p.Op == OpNe || p.Op == OpNin, nil
	}

	switch p.Op {
	case OpEq:
		return fmt.Sprint(actual) == fmt.Sprint(p.Value), nil
	case OpNe:
		return fmt.Sprint(actual) != fmt.Sprint(p.Value), nil
	case OpIn:
		return sliceContains(p.Value, actual), nil
	case OpNin:
		return !sliceContains(p.Value, actual), nil
	case OpGt, OpGte, OpLt, OpLte:
		a, okA := toFloat(actual)
		b, okB := toFloat(p.Value)
		if !okA || !okB {
			return false, nil
		}
		switch p.Op {
		case OpGt:
			return a > b, nil
		case OpGte:
			return a >= b, nil
		case OpLt:
			return a < b, nil
		case OpLte:
			return a <= b, nil
		}
	case OpRegex:
		re, err := regexp.Compile(fmt.Sprint(p.Value))
		if err != nil {
			return false, err
		}
		return re.MatchString(fmt.Sprint(actual)), nil
	default:
		return false, fmt.Errorf("unsupported operator %q", p.Op)
	}
	return false, nil
}

func lookupRouteField(ctx RouteContext, field string) (any, bool) {
	if field == "url" {
		return ctx.URL, ctx.URL != ""
	}
	if key, ok := strings.CutPrefix(field, "metadata."); ok {
		v, exists := ctx.Metadata[key]
		return v, exists
	}
	if key, ok := strings.CutPrefix(field, "params."); ok {
		v, exists := ctx.Params[key]
		return v, exists
	}
	if v, exists := ctx.Metadata[field]; exists {
		return v, true
	}
	v, exists := ctx.Params[field]
	return v, exists
}

func sliceContains(haystack, needle any) bool {
	want := fmt.Sprint(needle)
	switch s := haystack.(type) {
	case []string:
		for _, item := range s {
			if item == want {
				return true
			}
		}
	case []any:
		for _, item := range s {
			if fmt.Sprint(item) == want {
				return true
			}
		}
	}
	return false
}

func toFloat(v any) (float64, bool) {
	switch n := v.(type) {
	case int:
		return float64(n), true
	case int64:
		return float64(n), true
	case float64:
		return n, true
	case float32:
		return float64(n), true
	default:
		return 0, false
	}
}
