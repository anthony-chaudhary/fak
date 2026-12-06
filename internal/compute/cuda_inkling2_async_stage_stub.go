//go:build !(cuda && cgo)

package compute

func Inkling2AsyncStageStats() (copies, handoffs uint64) {
	return 0, 0
}
