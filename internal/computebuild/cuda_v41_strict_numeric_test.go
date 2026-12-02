package computebuild

import (
	"context"
	"reflect"
	"testing"
)

// fak-test:runtime fast est=100ms lane=default
func TestCUDAV41OptInFlagsAreInertWhenDisabled(t *testing.T) {
	base := []string{"-O3", "-std=c++17"}
	if got, err := cudaV41RoutedSwiGLUFlags(context.Background(), base, nil); err != nil || !reflect.DeepEqual(got, base) {
		t.Fatalf("swiglu default flags changed: %v %v", got, err)
	}
	if got, err := cudaV41BF16PublishFlags(context.Background(), base, nil); err != nil || !reflect.DeepEqual(got, base) {
		t.Fatalf("bf16 default flags changed: %v %v", got, err)
	}
}

// fak-test:runtime fast est=100ms lane=default
func TestCUDAV41OptInFlagsSelfSufficientWithRouterOff(t *testing.T) {
	base := []string{"-O3", "-std=c++17"}
	strict := []string{"--ftz=false", "--prec-div=true", "--prec-sqrt=true", "--fmad=false"}
	ctx := context.WithValue(context.Background(), cudaV41RoutedSwiGLUKey{}, true)
	want := append(append([]string(nil), base...), "-DFAK_CUDA_V41_ROUTED_SWIGLU")
	want = append(want, strict...)
	if got, err := cudaV41RoutedSwiGLUFlags(ctx, base, nil); err != nil || !reflect.DeepEqual(got, want) {
		t.Fatalf("swiglu router-off flags=%v err=%v want=%v", got, err, want)
	}
	// Router already supplied the strict set: no duplicates.
	routed := append(append([]string(nil), base...), strict...)
	withRouter := append(append([]string(nil), routed...), "-DFAK_CUDA_V41_ROUTED_SWIGLU")
	if got, err := cudaV41RoutedSwiGLUFlags(ctx, routed, nil); err != nil || !reflect.DeepEqual(got, withRouter) {
		t.Fatalf("swiglu router-on flags=%v err=%v want=%v", got, err, withRouter)
	}
	// A conflicting strict value still refuses.
	if _, err := cudaV41RoutedSwiGLUFlags(ctx, base, []string{"NVCC_APPEND_FLAGS=--fmad=true"}); err == nil {
		t.Fatal("swiglu accepted fmad=true")
	}
	bctx := context.WithValue(context.Background(), cudaV41BF16PublishKey{}, true)
	bfWant := append(append([]string(nil), routed...), "-DFAK_CUDA_V41_BF16_PUBLISH")
	if got, err := cudaV41BF16PublishFlags(bctx, routed, nil); err != nil || !reflect.DeepEqual(got, bfWant) {
		t.Fatalf("bf16 router-on flags=%v err=%v want=%v", got, err, bfWant)
	}
}
