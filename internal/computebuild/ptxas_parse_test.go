package computebuild

import (
	"errors"
	"reflect"
	"strings"
	"testing"
	"testing/iotest"
)

func TestParsePTXASOutputUnified(t *testing.T) {
	t.Parallel()
	const sample = "" +
		"nvcc warning : diagnostic before kernel\r\n" +
		"ptxas info    : 0 bytes gmem\r\n" +
		"ptxas info    : 128 bytes gmem, 64 bytes cmem[4]\n" +
		"ptxas info    : Compiling entry function '_Z14my_gemm_kernelPKfS0_Pfiii' for 'sm_89'\r\n" +
		"ptxas info    : Function properties for _Z14my_gemm_kernelPKfS0_Pfiii\r\n" +
		"    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\r\n" +
		"ptxas info    : Used 32 registers, 4096 bytes smem, 384 bytes cmem[0]\r\n" +
		"ptxas info    : Compiling entry function 'flash_attn_kernel' for 'sm_120'\n" +
		"ptxas info    : Function properties for _Z10helper_fnv\n" +
		"    16 bytes stack frame, 4 bytes spill stores, 4 bytes spill loads\n" +
		"ptxas info    : Function properties for flash_attn_kernel\n" +
		"    64 bytes stack frame, 24 bytes spill stores, 48 bytes spill loads\n" +
		"ptxas info    : Used 64 registers, 16384 bytes smem, 352 bytes cmem[0], 16 bytes cmem[2]\n" +
		"ptxas info    : Compiling entry function 'cum_stack_kernel' for 'sm_90'\n" +
		"ptxas info    : Used 48 registers, used 16 barriers, 128 cumulative stack size, 2048 bytes smem\n" +
		"ptxas info    : Compiling entry function 'incomplete_kernel' for 'sm_100'\n"

	got := ParsePTXASOutput(sample)
	want := []PTXASResourceStats{
		{
			KernelName:         "_Z14my_gemm_kernelPKfS0_Pfiii",
			Arch:               "sm_89",
			RegistersPerThread: 32,
			StaticSmemBytes:    4096,
			ConstantMemBytes:   384,
		},
		{
			KernelName:         "flash_attn_kernel",
			Arch:               "sm_120",
			RegistersPerThread: 64,
			SpillStoresBytes:   24,
			SpillLoadsBytes:    48,
			StaticSmemBytes:    16384,
			StackFrameBytes:    64,
			ConstantMemBytes:   368,
		},
		{
			KernelName:         "cum_stack_kernel",
			Arch:               "sm_90",
			RegistersPerThread: 48,
			StaticSmemBytes:    2048,
			StackFrameBytes:    128,
		},
	}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("ParsePTXASOutput mismatch:\ngot:  %+v\nwant: %+v", got, want)
	}

	report, err := ParsePTXASLog(strings.NewReader(sample))
	if err != nil {
		t.Fatalf("ParsePTXASLog: %v", err)
	}
	if report.Counts.Entries != 4 || report.Counts.Incomplete != 1 || report.Counts.CalleeBlocks != 1 {
		t.Fatalf("unexpected counts: %+v", report.Counts)
	}
	if !reflect.DeepEqual(report.ArchsSeen, []string{"sm_100", "sm_120", "sm_89", "sm_90"}) {
		t.Fatalf("archs = %v", report.ArchsSeen)
	}
}

func TestParsePTXASLogReaderError(t *testing.T) {
	t.Parallel()
	_, err := ParsePTXASLog(iotest.ErrReader(errors.New("boom")))
	if err == nil || !strings.Contains(err.Error(), "boom") {
		t.Fatalf("err = %v, want boom", err)
	}
}
