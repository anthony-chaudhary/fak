//go:build !linux

package main

func startServeEarlyReadahead(string) func() {
	return func() {}
}
