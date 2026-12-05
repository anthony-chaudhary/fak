// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// License and notice: THIRD_PARTY_NOTICES.md ("vLLM").
package modelengine

import "github.com/anthony-chaudhary/fak/internal/abi"

func newNativeRequestOutboxForLane(overlap bool, budget int) chan abi.EngineToken {
	capacity := 1
	if overlap && nativeOutputIsolationEnabled {
		capacity = genTokens
		if budget > capacity {
			capacity = budget
		}
	}
	return make(chan abi.EngineToken, capacity)
}
