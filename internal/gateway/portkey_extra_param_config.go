package gateway

import (
	"errors"
	"fmt"
)

// ParamRule defines normalization, default, and numeric range bounds for one
// provider parameter.
type ParamRule struct {
	TargetName string
	Default    any
	Min        *float64
	Max        *float64
	Required   bool
}

// ErrParamValidation is returned when a required parameter is missing or out of bounds.
var ErrParamValidation = errors.New("gateway: parameter validation failed")

// NormalizeProviderParams applies defaults, key renames, and range checks for
// a declarative provider parameter schema.
func NormalizeProviderParams(input map[string]any, rules map[string]ParamRule) (map[string]any, error) {
	out := make(map[string]any, len(rules))
	for srcName, rule := range rules {
		val, exists := input[srcName]
		if !exists || val == nil {
			if rule.Default != nil {
				val = rule.Default
				exists = true
			} else if rule.Required {
				return nil, fmt.Errorf("%w: missing required %q", ErrParamValidation, srcName)
			}
		}
		if !exists {
			continue
		}
		if rule.Min != nil || rule.Max != nil {
			num, ok := toFloat(val)
			if !ok {
				return nil, fmt.Errorf("%w: %q must be numeric", ErrParamValidation, srcName)
			}
			if rule.Min != nil && num < *rule.Min {
				return nil, fmt.Errorf("%w: %q=%v < min %v", ErrParamValidation, srcName, num, *rule.Min)
			}
			if rule.Max != nil && num > *rule.Max {
				return nil, fmt.Errorf("%w: %q=%v > max %v", ErrParamValidation, srcName, num, *rule.Max)
			}
		}
		dest := rule.TargetName
		if dest == "" {
			dest = srcName
		}
		out[dest] = val
	}
	return out, nil
}
