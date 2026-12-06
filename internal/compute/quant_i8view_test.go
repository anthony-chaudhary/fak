package compute

// i8CopyForTest is the byte-by-byte copy oracle. It lives only in tests so production code
// reads weights through i8View instead of copying them per call.
func i8CopyForTest(s []int8) []byte {
	b := make([]byte, len(s))
	for i, v := range s {
		b[i] = byte(v)
	}
	return b
}
