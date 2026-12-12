package main

import (
	"encoding/json"
	"net/http"
	"net/url"
	"os"
	"os/exec"
	"path/filepath"
	"testing"
)

func writeLazyAuthFile(t *testing.T, authDir, name, email, home string) {
	t.Helper()
	raw, err := json.Marshal(map[string]any{"type": "agy", "email": email, "home": home})
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(authDir, name), raw, 0o600); err != nil {
		t.Fatal(err)
	}
}

func TestAccountsListDoesNotProbeLimits(t *testing.T) {
	authDir := t.TempDir()
	setAuthDir(authDir)
	t.Cleanup(func() { setAuthDir("") })
	home := t.TempDir()
	signInAccount(t, home, "lazy@example.com")
	writeLazyAuthFile(t, authDir, "antigravity-lazy@example.com.json", "lazy@example.com", home)
	calls := stubLimits(t, fixtureLimits(t), nil)

	resp := handleManagement(managementRequest{Method: "GET", Path: "/v0/management/agy/accounts"})
	var report accountsReport
	if err := json.Unmarshal(resp.Body, &report); err != nil || resp.StatusCode != http.StatusOK {
		t.Fatalf("status=%d err=%v body=%s", resp.StatusCode, err, resp.Body)
	}
	if len(report.Accounts) != 1 || !report.Accounts[0].SignedIn || len(report.Accounts[0].Groups) != 0 {
		t.Fatalf("report = %#v", report)
	}
	if *calls != 0 {
		t.Fatalf("listing accounts probed limits %d times", *calls)
	}
}

func TestAccountLimitsRoute(t *testing.T) {
	authDir := t.TempDir()
	setAuthDir(authDir)
	t.Cleanup(func() { setAuthDir("") })
	home := t.TempDir()
	signInAccount(t, home, "one@example.com")
	writeLazyAuthFile(t, authDir, "antigravity-one@example.com.json", "one@example.com", home)
	if err := os.WriteFile(filepath.Join(authDir, "codex-other.json"), []byte(`{"type":"codex"}`), 0o600); err != nil {
		t.Fatal(err)
	}
	calls := stubLimits(t, fixtureLimits(t), nil)

	limitsRoute := func(query url.Values) managementResponse {
		return handleManagement(managementRequest{Method: "GET", Path: "/v0/management/agy/limits", Query: query})
	}
	file := "antigravity-one@example.com.json"

	resp := limitsRoute(url.Values{"file": {file}})
	var report limitsReport
	if err := json.Unmarshal(resp.Body, &report); err != nil || resp.StatusCode != http.StatusOK {
		t.Fatalf("status=%d err=%v body=%s", resp.StatusCode, err, resp.Body)
	}
	if len(report.Groups) != 2 || report.FetchedAt == "" || *calls != 1 {
		t.Fatalf("report=%#v calls=%d", report, *calls)
	}
	if resp.Headers.Get("Cache-Control") != "no-store" {
		t.Fatal("account limits must not be stored by HTTP caches")
	}

	_ = limitsRoute(url.Values{"file": {file}})
	if *calls != 1 {
		t.Fatalf("cached limits fetched again: calls=%d", *calls)
	}

	_ = limitsRoute(url.Values{"file": {file}, "refresh": {"1"}})
	if *calls != 2 {
		t.Fatalf("refresh did not refetch: calls=%d", *calls)
	}

	// A directory with a .json name fails ReadFile even when the test runs as root.
	if err := os.Mkdir(filepath.Join(authDir, "directory.json"), 0o700); err != nil {
		t.Fatal(err)
	}
	for file, want := range map[string]int{
		"../secret.json":   http.StatusBadRequest,
		"note.txt":         http.StatusBadRequest,
		"missing.json":     http.StatusNotFound,
		"codex-other.json": http.StatusNotFound,
		"directory.json":   http.StatusInternalServerError,
	} {
		if resp := limitsRoute(url.Values{"file": {file}}); resp.StatusCode != want {
			t.Errorf("file %q: status=%d, want %d; body=%s", file, resp.StatusCode, want, resp.Body)
		}
	}
}

func TestKeylessLimitsRouteIsolation(t *testing.T) {
	authDir := t.TempDir()
	setAuthDir(authDir)
	t.Cleanup(func() { setAuthDir("") })

	prev := fetchLimitsFunc
	var got []string
	fetchLimitsFunc = func(cfg pluginConfig) (agyLimits, error) {
		got = append(got, cfg.AccountHome)
		return fixtureLimits(t), nil
	}
	invalidateLimits()
	t.Cleanup(func() {
		fetchLimitsFunc = prev
		invalidateLimits()
	})

	// 0 enabled agy accounts in authDir -> 404, must never probe process HOME.
	resp := handleManagement(managementRequest{Method: "GET", Path: "/v0/management/agy/limits"})
	if resp.StatusCode != http.StatusNotFound || len(got) != 0 {
		t.Fatalf("zero accounts: status=%d probed=%q body=%s", resp.StatusCode, got, resp.Body)
	}

	// 1 enabled agy account with dedicated home -> 200, probes that home.
	home := t.TempDir()
	signInAccount(t, home, "one@example.com")
	writeLazyAuthFile(t, authDir, "antigravity-one@example.com.json", "one@example.com", home)
	resp = handleManagement(managementRequest{Method: "GET", Path: "/v0/management/agy/limits"})
	if resp.StatusCode != http.StatusOK || len(got) != 1 || got[0] != home {
		t.Fatalf("single account: status=%d probed=%q body=%s", resp.StatusCode, got, resp.Body)
	}

	// 2 enabled agy accounts -> 200 map keyed by auth file, never probes process HOME.
	home2 := t.TempDir()
	signInAccount(t, home2, "two@example.com")
	writeLazyAuthFile(t, authDir, "antigravity-two@example.com.json", "two@example.com", home2)
	got = nil
	resp = handleManagement(managementRequest{Method: "GET", Path: "/v0/management/agy/limits"})
	if resp.StatusCode != http.StatusOK || len(got) != 1 || got[0] != home2 {
		t.Fatalf("multiple accounts: status=%d probed=%q body=%s", resp.StatusCode, got, resp.Body)
	}
	var multi struct {
		Provider string                  `json:"provider"`
		Accounts map[string]limitsReport `json:"accounts"`
	}
	if err := json.Unmarshal(resp.Body, &multi); err != nil {
		t.Fatalf("decode multi-account response: %v", err)
	}
	if len(multi.Accounts) != 2 || len(multi.Accounts["antigravity-one@example.com.json"].Groups) != 2 || len(multi.Accounts["antigravity-two@example.com.json"].Groups) != 2 {
		t.Fatalf("unexpected multi-account response: %+v", multi)
	}
}

func TestApplyAccountEnvDisablesAutoUpdate(t *testing.T) {
	cmd := exec.Command("true")
	applyAccountEnv(cmd, pluginConfig{AccountHome: t.TempDir()})
	found := false
	for _, kv := range cmd.Env {
		if kv == "AGY_CLI_DISABLE_AUTO_UPDATE=true" {
			found = true
		}
	}
	if !found {
		t.Fatalf("AGY_CLI_DISABLE_AUTO_UPDATE=true missing from child env")
	}
}
