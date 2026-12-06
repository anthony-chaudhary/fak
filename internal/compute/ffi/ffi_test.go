package ffi

import (
	"errors"
	"os"
	"runtime"
	"testing"
)

func systemTestLibrary() (libPath, pidSym, mathSym string) {
	switch runtime.GOOS {
	case "windows":
		return "kernel32.dll", "GetCurrentProcessId", "MulDiv"
	case "darwin":
		return "/usr/lib/libSystem.B.dylib", "getpid", "abs"
	default:
		return "libc.so.6", "getpid", "abs"
	}
}

func TestOpenSymSyscallNAndClose(t *testing.T) {
	libPath, pidSym, mathSym := systemTestLibrary()

	lib, err := Open(libPath)
	if err != nil {
		t.Fatalf("Open(%q) failed: %v", libPath, err)
	}
	defer func() {
		_ = lib.Close()
	}()

	if lib.Handle() == 0 {
		t.Fatalf("Open(%q) returned zero handle", libPath)
	}
	if lib.Path() != libPath {
		t.Fatalf("Path() = %q, want %q", lib.Path(), libPath)
	}

	t.Run("invoke_getpid", func(t *testing.T) {
		fn, err := lib.Sym(pidSym)
		if err != nil {
			t.Fatalf("Sym(%q) failed: %v", pidSym, err)
		}
		if fn == 0 {
			t.Fatalf("Sym(%q) returned zero address", pidSym)
		}
		r1, _, err := SyscallN(fn)
		if err != nil {
			t.Fatalf("SyscallN(%q) failed: %v", pidSym, err)
		}
		want := os.Getpid()
		if int(r1) != want {
			t.Fatalf("%s() = %d, want %d", pidSym, int(r1), want)
		}
	})

	t.Run("invoke_with_args", func(t *testing.T) {
		fn, err := lib.Sym(mathSym)
		if err != nil {
			t.Fatalf("Sym(%q) failed: %v", mathSym, err)
		}
		if runtime.GOOS == "windows" {
			r1, _, err := SyscallN(fn, 6, 7, 3)
			if err != nil {
				t.Fatalf("SyscallN(MulDiv) failed: %v", err)
			}
			if int32(r1) != 14 {
				t.Fatalf("MulDiv(6, 7, 3) = %d, want 14", int32(r1))
			}
		} else {
			neg := int32(-42)
			r1, _, err := SyscallN(fn, uintptr(neg))
			if err != nil {
				t.Fatalf("SyscallN(abs) failed: %v", err)
			}
			if int32(r1) != 42 {
				t.Fatalf("abs(-42) = %d, want 42", int32(r1))
			}
		}
	})

	t.Run("missing_symbol", func(t *testing.T) {
		_, err := lib.Sym("fak_ffi_nonexistent_symbol_987654321")
		if err == nil {
			t.Fatal("expected error for missing symbol, got nil")
		}
	})

	t.Run("empty_symbol", func(t *testing.T) {
		_, err := lib.Sym("")
		if !errors.Is(err, ErrEmptySymbol) {
			t.Fatalf("Sym(\"\") error = %v, want %v", err, ErrEmptySymbol)
		}
	})

	t.Run("close_and_post_close_guards", func(t *testing.T) {
		if err := lib.Close(); err != nil {
			t.Fatalf("Close() failed: %v", err)
		}
		if err := lib.Close(); err != nil {
			t.Fatalf("second Close() failed: %v", err)
		}
		if lib.Handle() != 0 {
			t.Fatalf("Handle() after Close = %#x, want 0", lib.Handle())
		}
		_, err := lib.Sym(pidSym)
		if !errors.Is(err, ErrClosedLibrary) {
			t.Fatalf("Sym after Close error = %v, want %v", err, ErrClosedLibrary)
		}
	})
}

func TestOpenMissingAndEmptyLibrary(t *testing.T) {
	t.Run("empty_path", func(t *testing.T) {
		_, err := Open("")
		if !errors.Is(err, ErrEmptyPath) {
			t.Fatalf("Open(\"\") error = %v, want %v", err, ErrEmptyPath)
		}
	})

	t.Run("missing_library", func(t *testing.T) {
		_, err := Open("fak_ffi_missing_library_987654321.dll")
		if err == nil {
			t.Fatal("expected error for missing library, got nil")
		}
	})
}

func TestSyscallNValidation(t *testing.T) {
	t.Run("nil_fn", func(t *testing.T) {
		_, _, err := SyscallN(0)
		if !errors.Is(err, ErrNilFunction) {
			t.Fatalf("SyscallN(0) error = %v, want %v", err, ErrNilFunction)
		}
	})

	t.Run("too_many_args", func(t *testing.T) {
		args := make([]uintptr, MaxSyscallArgs+1)
		_, _, err := SyscallN(1, args...)
		if !errors.Is(err, ErrTooManyArgs) {
			t.Fatalf("SyscallN(33 args) error = %v, want %v", err, ErrTooManyArgs)
		}
	})
}

func TestPackArgsAndCString(t *testing.T) {
	t.Run("pack_args_valid", func(t *testing.T) {
		dst := []uintptr{99, 99, 99, 99}
		n, err := PackArgs(dst, 10, 20)
		if err != nil {
			t.Fatalf("PackArgs failed: %v", err)
		}
		if n != 2 {
			t.Fatalf("PackArgs count = %d, want 2", n)
		}
		if dst[0] != 10 || dst[1] != 20 || dst[2] != 0 || dst[3] != 0 {
			t.Fatalf("PackArgs dst = %v, want [10 20 0 0]", dst)
		}
	})

	t.Run("pack_args_short_dst", func(t *testing.T) {
		dst := make([]uintptr, 1)
		_, err := PackArgs(dst, 1, 2)
		if !errors.Is(err, ErrShortArgBuffer) {
			t.Fatalf("PackArgs short dst error = %v, want %v", err, ErrShortArgBuffer)
		}
	})

	t.Run("pack_args_too_many", func(t *testing.T) {
		dst := make([]uintptr, MaxSyscallArgs+1)
		args := make([]uintptr, MaxSyscallArgs+1)
		_, err := PackArgs(dst, args...)
		if !errors.Is(err, ErrTooManyArgs) {
			t.Fatalf("PackArgs too many error = %v, want %v", err, ErrTooManyArgs)
		}
	})

	t.Run("cstring_valid", func(t *testing.T) {
		buf, ptr, err := CString("abc")
		if err != nil {
			t.Fatalf("CString failed: %v", err)
		}
		if ptr == 0 {
			t.Fatal("CString returned zero pointer")
		}
		if len(buf) != 4 || buf[0] != 'a' || buf[1] != 'b' || buf[2] != 'c' || buf[3] != 0 {
			t.Fatalf("CString buf = %v, want [97 98 99 0]", buf)
		}
	})

	t.Run("cstring_embedded_nul", func(t *testing.T) {
		_, _, err := CString("a\x00b")
		if !errors.Is(err, ErrNulByte) {
			t.Fatalf("CString embedded NUL error = %v, want %v", err, ErrNulByte)
		}
	})
}

func TestNoCgoRegistrationGuard(t *testing.T) {
	prev := NoCgoProvider()
	t.Cleanup(func() {
		resetNoCgoProviderForTest()
		if prev != "" {
			_ = RegisterNoCgoProvider(prev)
		}
	})

	resetNoCgoProviderForTest()

	if err := RegisterNoCgoProvider(""); err == nil {
		t.Fatal("expected error for empty provider name, got nil")
	}
	if err := RegisterNoCgoProvider(DefaultNoCgoProvider); err != nil {
		t.Fatalf("first RegisterNoCgoProvider failed: %v", err)
	}
	if got := NoCgoProvider(); got != DefaultNoCgoProvider {
		t.Fatalf("NoCgoProvider() = %q, want %q", got, DefaultNoCgoProvider)
	}
	if err := RegisterNoCgoProvider(DefaultNoCgoProvider); err != nil {
		t.Fatalf("idempotent RegisterNoCgoProvider failed: %v", err)
	}
	if err := RegisterNoCgoProvider("competing/goffi"); !errors.Is(err, ErrDuplicateNoCgoProvider) {
		t.Fatalf("competing RegisterNoCgoProvider error = %v, want %v", err, ErrDuplicateNoCgoProvider)
	}
}
