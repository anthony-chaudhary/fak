//go:build race

package superstream

// raceAllocFactor scales absolute allocation bounds: the race detector
// allocates shadow metadata per access, inflating TotalAlloc by a constant
// factor that does not grow with the queue length.
const raceAllocFactor = 2
