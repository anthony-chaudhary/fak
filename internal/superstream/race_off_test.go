//go:build !race

package superstream

// raceAllocFactor scales absolute allocation bounds; 1 leaves them exact
// outside the race detector.
const raceAllocFactor = 1
