// SPDX-License-Identifier: Apache-2.0
package compute

import "testing"

// Pure env-gate witnesses: they need no CUDA device and no cgo, so they run in
// the default build. Device-backed method witnesses live in
// cuda_v41_optin_default_test.go under the candidate tag set.

func clearV41OptIns(t *testing.T) {
	t.Helper()
	for _, env := range []string{v41EnvBF16Publish, v41EnvRoutedSwiGLU, v41EnvRoutedLayer, v41EnvDeferredRead, v41EnvGroupedUnion} {
		t.Setenv(env, "")
	}
}

// fak-test:runtime fast est=10ms lane=default
func TestV41OptInDefaultOff(t *testing.T) {
	clearV41OptIns(t)
	if v41BF16PublishAdmitted() || v41RoutedSwiGLUAdmitted() || v41RoutedLayerAdmitted() || v41DeferredReadAdmitted() || v41UnionEnabled() {
		t.Fatal("V4.1 candidate gate admitted with every opt-in unset")
	}
}

// fak-test:runtime fast est=10ms lane=default
func TestV41OptInExactOnly(t *testing.T) {
	clearV41OptIns(t)
	for _, value := range []string{"1", "ON", "true", "yes", " on", "on "} {
		t.Setenv(v41EnvBF16Publish, value)
		t.Setenv(v41EnvRoutedLayer, value)
		if v41BF16PublishAdmitted() || v41RoutedLayerAdmitted() {
			t.Fatalf("non-\"on\" value %q admitted a gate", value)
		}
	}
}

// fak-test:runtime fast est=10ms lane=default
func TestV41OptInEachGateIsIndependent(t *testing.T) {
	cases := []struct {
		env  string
		gate func() bool
	}{
		{v41EnvBF16Publish, v41BF16PublishAdmitted},
		{v41EnvRoutedSwiGLU, v41RoutedSwiGLUAdmitted},
		{v41EnvRoutedLayer, v41RoutedLayerAdmitted},
		{v41EnvDeferredRead, v41DeferredReadAdmitted},
	}
	for _, c := range cases {
		clearV41OptIns(t)
		t.Setenv(c.env, "on")
		if !c.gate() {
			t.Fatalf("%s=on did not admit its gate", c.env)
		}
		for _, other := range cases {
			if other.env != c.env && other.gate() {
				t.Fatalf("%s=on also admitted %s", c.env, other.env)
			}
		}
	}
}

// fak-test:runtime fast est=10ms lane=default
func TestV41GroupedUnionAdmitsNoDeviceSeam(t *testing.T) {
	clearV41OptIns(t)
	t.Setenv(v41EnvGroupedUnion, "on")
	if !v41UnionEnabled() {
		t.Fatal("grouped-union=on not read")
	}
	if v41BF16PublishAdmitted() || v41RoutedSwiGLUAdmitted() || v41RoutedLayerAdmitted() || v41DeferredReadAdmitted() || V41DeviceRouteOptedIn() {
		t.Fatal("grouped-union=on must not admit the device seams; each keeps its own env")
	}
	t.Setenv(v41EnvBF16Publish, "on")
	if V41DeviceRouteOptedIn() {
		t.Fatal("BF16 publish alone must not opt in the device route")
	}
	t.Setenv(v41EnvRoutedSwiGLU, "on")
	if !V41DeviceRouteOptedIn() {
		t.Fatal("BF16 publish and routed SwiGLU both on must opt in the device route")
	}
}
