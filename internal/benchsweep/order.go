// Package benchsweep orders benchmark combos and plans server restarts.
package benchsweep

import "sort"

type Combo struct {
	ID        string
	ConfigKey string
	Params    map[string]string
}

func SortCombos(combos []Combo) []Combo {
	out := make([]Combo, len(combos))
	copy(out, combos)
	sort.SliceStable(out, func(i, j int) bool {
		return out[i].ConfigKey < out[j].ConfigKey
	})
	return out
}

type ExcludedCombo struct {
	Combo     Combo
	ConfigKey string
	Reason    string
}

type ConfigGroup struct {
	ConfigKey string
	Combos    []Combo
}

type RestartPlan struct {
	Ordered        []Combo
	Groups         []ConfigGroup
	DistinctGroups int
	Restarts       int
	Excluded       []ExcludedCombo
}

func BuildRestartPlan(combos []Combo, failedConfigs map[string]string) RestartPlan {
	plan := RestartPlan{}
	kept := make([]Combo, 0, len(combos))
	for _, c := range combos {
		if reason, failed := failedConfigs[c.ConfigKey]; failed {
			plan.Excluded = append(plan.Excluded, ExcludedCombo{
				Combo:     c,
				ConfigKey: c.ConfigKey,
				Reason:    reason,
			})
			continue
		}
		kept = append(kept, c)
	}
	plan.Ordered = SortCombos(kept)
	for _, c := range plan.Ordered {
		if n := len(plan.Groups); n > 0 && plan.Groups[n-1].ConfigKey == c.ConfigKey {
			plan.Groups[n-1].Combos = append(plan.Groups[n-1].Combos, c)
			continue
		}
		plan.Groups = append(plan.Groups, ConfigGroup{
			ConfigKey: c.ConfigKey,
			Combos:    []Combo{c},
		})
	}
	plan.DistinctGroups = len(plan.Groups)
	plan.Restarts = plan.DistinctGroups - 1
	if plan.Restarts < 0 {
		plan.Restarts = 0
	}
	return plan
}
