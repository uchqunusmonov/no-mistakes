package cli

import (
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"

	"github.com/kunchenguid/no-mistakes/internal/telemetry"
)

func TestDoctorAgentChecksIncludesJcode(t *testing.T) {
	for _, check := range doctorAgentChecks() {
		if check.name != "jcode" {
			continue
		}
		if len(check.binaries) != 1 || check.binaries[0] != "jcode" {
			t.Fatalf("jcode doctor binaries = %v, want [jcode]", check.binaries)
		}
		return
	}
	t.Fatal("doctor checks do not include the first-class jcode agent")
}

func TestDoctorListsJcodeAgent(t *testing.T) {
	restore := telemetry.SetDefaultForTesting(&telemetryRecorder{})
	defer restore()

	nmHome := t.TempDir()
	t.Setenv("NM_HOME", nmHome)

	binDir := t.TempDir()
	jcodePath := writeFakeJcodeBinary(t, binDir)

	sep := string(os.PathListSeparator)
	t.Setenv("PATH", binDir+sep+os.Getenv("PATH"))

	out, err := executeCmd("doctor")
	if err != nil {
		t.Fatalf("doctor failed: %v\n%s", err, out)
	}
	if !strings.Contains(out, "jcode") {
		t.Fatalf("doctor report missing jcode agent entry:\n%s", out)
	}
	if !strings.Contains(out, jcodePath) {
		t.Fatalf("doctor did not detect jcode at %q:\n%s", jcodePath, out)
	}
}

func writeFakeJcodeBinary(t *testing.T, dir string) string {
	t.Helper()
	if runtime.GOOS == "windows" {
		dst := filepath.Join(dir, "jcode.cmd")
		if err := os.WriteFile(dst, []byte("@echo off\r\nexit /b 0\r\n"), 0o755); err != nil {
			t.Fatal(err)
		}
		return dst
	}
	dst := filepath.Join(dir, "jcode")
	if err := os.WriteFile(dst, []byte("#!/bin/sh\nexit 0\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	return dst
}
