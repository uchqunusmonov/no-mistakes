package agent

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"reflect"
	"runtime"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/kunchenguid/no-mistakes/internal/agentcfg"
	"github.com/kunchenguid/no-mistakes/internal/types"
)

func TestJcodeAgent_BuildArgs(t *testing.T) {
	t.Run("default flags with cwd", func(t *testing.T) {
		a := &jcodeAgent{bin: "jcode"}
		got := a.buildArgs("/work/repo", "Reply with OK", "")
		want := []string{
			"--quiet", "--no-update", "--no-selfdev",
			"--cwd", "/work/repo",
			"run", "--ndjson", "--", "Reply with OK",
		}
		if !reflect.DeepEqual(got, want) {
			t.Fatalf("buildArgs = %v, want %v", got, want)
		}
	})

	t.Run("omits cwd when empty and includes resume and extraArgs", func(t *testing.T) {
		a := &jcodeAgent{
			bin:       "jcode",
			extraArgs: []string{"--provider", "antigravity", "--model", "gemini-2.5-flash"},
		}
		got := a.buildArgs("", "--- leading dash prompt", "session_abc_123")
		want := []string{
			"--quiet", "--no-update", "--no-selfdev",
			"--resume", "session_abc_123",
			"--provider", "antigravity", "--model", "gemini-2.5-flash",
			"run", "--ndjson", "--", "--- leading dash prompt",
		}
		if !reflect.DeepEqual(got, want) {
			t.Fatalf("buildArgs = %v, want %v", got, want)
		}
	})
}

func TestJcodeAgent_Capabilities(t *testing.T) {
	a := &jcodeAgent{bin: "jcode"}
	if a.Name() != "jcode" {
		t.Fatalf("Name() = %q, want jcode", a.Name())
	}
	if !ReportsAgentAttempts(a) {
		t.Fatal("ReportsAgentAttempts(jcode) = false, want true")
	}
	if !SupportsSessionResume(a) {
		t.Fatal("SupportsSessionResume(jcode) = false, want true")
	}
	if !SupportsSessionProvider(a, "jcode") {
		t.Fatal("SupportsSessionProvider(jcode, jcode) = false, want true")
	}
	if SupportsSessionProvider(a, "claude") {
		t.Fatal("SupportsSessionProvider(jcode, claude) = true, want false")
	}
	if NeutralizesGateInstructions(a) {
		t.Fatal("NeutralizesGateInstructions(jcode) = true, want false")
	}
}

func TestJcodeParser_LiveNDJSONEvents(t *testing.T) {
	// Matches real `jcode v1.1.2 run --ndjson` event shapes.
	stream := strings.Join([]string{
		`{"model":"gemini-2.5-flash","provider":"antigravity","session_id":"session_gorilla_1","type":"start"}`,
		`{"client_ids":[],"content":"<system-reminder>mcp</system-reminder>","display_role":"system","point":"context","tools_skipped":null,"type":"soft_interrupt_injected"}`,
		`{"connection":"https","type":"connection_type"}`,
		`{"phase":"authenticating","type":"connection_phase"}`,
		`{"phase":"streaming","type":"connection_phase"}`,
		`{"cache_creation_input":null,"cache_read_input":null,"input":23471,"output":102,"type":"tokens"}`,
		`{"id":"call_1","name":"bash","type":"tool_start"}`,
		`{"delta":"{\"command\":\"echo hi\"}","type":"tool_input"}`,
		`{"id":"call_1","name":"bash","type":"tool_exec"}`,
		`{"error":null,"id":"call_1","name":"bash","output":"hi\n","type":"tool_done"}`,
		`{"text":"Hello ","type":"text_delta"}`,
		`{"text":"world","type":"text_delta"}`,
		`{"stop_reason":"STOP","type":"message_end"}`,
		`{"connection_phase":"streaming","connection_type":"https","model":"gemini-2.5-flash","provider":"antigravity","session_id":"session_gorilla_1","text":"Hello world","type":"done","usage":{"cache_creation_input_tokens":null,"cache_read_input_tokens":20350,"input_tokens":23663,"output_tokens":18}}`,
	}, "\n") + "\n"

	var chunks []string
	var lifecycle []LifecycleEvent
	p := &jcodeParser{
		onChunk:     func(s string) { chunks = append(chunks, s) },
		onLifecycle: func(ev LifecycleEvent) { lifecycle = append(lifecycle, ev) },
		pid:         42,
	}
	if err := p.parse(context.Background(), strings.NewReader(stream)); err != nil {
		t.Fatalf("parse: %v", err)
	}
	if !p.doneReceived {
		t.Fatal("expected doneReceived=true")
	}
	if got := p.finalText(); got != "Hello world" {
		t.Fatalf("finalText() = %q, want %q", got, "Hello world")
	}
	if !reflect.DeepEqual(chunks, []string{"Hello ", "world"}) {
		t.Fatalf("chunks = %v, want [Hello  world]", chunks)
	}
	if p.sessionID != "session_gorilla_1" {
		t.Fatalf("sessionID = %q, want session_gorilla_1", p.sessionID)
	}
	if p.model != "gemini-2.5-flash" || p.modelProvider != "antigravity" {
		t.Fatalf("model/provider = %q/%q, want gemini-2.5-flash/antigravity", p.model, p.modelProvider)
	}
	if !p.usage.Reported || p.usage.InputTokens != 23663 || p.usage.OutputTokens != 18 || p.usage.CacheReadTokens != 20350 {
		t.Fatalf("usage = %+v, want input=23663 output=18 cache_read=20350 reported=true", p.usage)
	}
	if p.usage.CacheCreationReported {
		t.Fatalf("CacheCreationReported = true for null cache_creation_input_tokens, want false")
	}
	if len(lifecycle) != 2 || lifecycle[0].Message != "jcode tool start: bash" || lifecycle[1].Message != "jcode tool done: bash" {
		t.Fatalf("lifecycle = %+v, want tool start/done for bash", lifecycle)
	}
}

func TestJcodeParser_CacheCreationReportedAndTextReplace(t *testing.T) {
	stream := strings.Join([]string{
		`{"model":"claude-opus-4-6","provider":"claude","session_id":"sess_cc","type":"start"}`,
		`{"text":"draft","type":"text_delta"}`,
		`{"text":"final text","type":"text_replace"}`,
		`{"type":"done","session_id":"sess_cc","model":"claude-opus-4-6","provider":"claude","text":"","usage":{"input_tokens":100,"output_tokens":20,"cache_read_input_tokens":50,"cache_creation_input_tokens":30}}`,
	}, "\n") + "\n"

	var chunks []string
	p := &jcodeParser{onChunk: func(s string) { chunks = append(chunks, s) }}
	if err := p.parse(context.Background(), strings.NewReader(stream)); err != nil {
		t.Fatalf("parse: %v", err)
	}
	if got := p.finalText(); got != "final text" {
		t.Fatalf("finalText() = %q, want %q", got, "final text")
	}
	if !reflect.DeepEqual(chunks, []string{"draft", "final text"}) {
		t.Fatalf("chunks = %v, want [draft final text]", chunks)
	}
	if !p.usage.CacheCreationReported || p.usage.CacheCreationTokens != 30 {
		t.Fatalf("cache creation = reported:%v tokens:%d, want true/30", p.usage.CacheCreationReported, p.usage.CacheCreationTokens)
	}
}

func TestJcodeParser_TokensFallbackOnErrorBeforeDone(t *testing.T) {
	stream := strings.Join([]string{
		`{"model":"gpt-5.4","provider":"OpenAI","session_id":"sess_err","type":"start"}`,
		`{"cache_creation_input":12,"cache_read_input":34,"input":500,"output":45,"type":"tokens"}`,
		`{"message":"connection reset by peer","model":"gpt-5.4","provider":"OpenAI","session_id":"sess_err","type":"error"}`,
	}, "\n") + "\n"

	p := &jcodeParser{}
	if err := p.parse(context.Background(), strings.NewReader(stream)); err != nil {
		t.Fatalf("parse: %v", err)
	}
	if p.errorMessage != "connection reset by peer" {
		t.Fatalf("errorMessage = %q", p.errorMessage)
	}
	res := p.failedResult()
	if res == nil {
		t.Fatal("expected non-nil failedResult")
	}
	if res.SessionID != "sess_err" || res.Provider != "jcode" || res.Model != "gpt-5.4" || res.ModelProvider != "OpenAI" {
		t.Fatalf("failedResult metadata = %+v", res)
	}
	if !res.UsageReported || res.Usage.InputTokens != 500 || res.Usage.OutputTokens != 45 || res.Usage.CacheReadTokens != 34 || res.Usage.CacheCreationTokens != 12 || !res.CacheCreationReported {
		t.Fatalf("failedResult usage = %+v", res.Usage)
	}
}

func writeFakeJcode(t *testing.T, dir, body string) string {
	t.Helper()
	if runtime.GOOS == "windows" {
		t.Skip("shell fixtures require POSIX sh")
	}
	path := filepath.Join(dir, "jcode")
	script := "#!/bin/sh\nset -eu\n" + body + "\n"
	if err := os.WriteFile(path, []byte(script), 0o755); err != nil {
		t.Fatalf("write fake jcode: %v", err)
	}
	return path
}

func TestJcodeAgent_Run_StreamingResumeAndModelFlags(t *testing.T) {
	dir := t.TempDir()
	argsFile := filepath.Join(dir, "args.txt")
	envFile := filepath.Join(dir, "env.txt")

	bin := writeFakeJcode(t, dir, `
printf '%s\n' "$@" > '`+argsFile+`'
printf 'GATE=%s\nCOMPACT=%s\nCUSTOM=%s\n' "${NO_MISTAKES_GATE:-}" "${COMPACT_ADVISER_DISABLE:-}" "${JCODE_TEST_VAR:-}" > '`+envFile+`'
printf '%s\n' '{"type":"start","session_id":"sess_jcode_99","model":"claude-opus-4-6","provider":"claude"}'
printf '%s\n' '{"type":"tool_start","id":"call_1","name":"read"}'
printf '%s\n' '{"type":"tool_done","id":"call_1","name":"read","output":"ok","error":null}'
printf '%s\n' '{"type":"text_delta","text":"All "}'
printf '%s\n' '{"type":"text_delta","text":"good"}'
printf '%s\n' '{"type":"done","session_id":"sess_jcode_99","model":"claude-opus-4-6","provider":"claude","text":"All good","usage":{"input_tokens":1200,"output_tokens":34,"cache_read_input_tokens":800,"cache_creation_input_tokens":50}}'
`)

	ag, err := NewWithOptions(types.AgentJcode, bin, []string{"--provider", "claude"}, Options{
		Profile: agentcfg.Profile{Model: "claude-opus-4-6"},
	})
	if err != nil {
		t.Fatalf("NewWithOptions: %v", err)
	}
	defer ag.Close()

	var chunks []string
	var phases []string
	var attempts []Attempt
	res, err := ag.Run(context.Background(), RunOpts{
		Prompt: "Verify changes",
		CWD:    dir,
		Env:    []string{"JCODE_TEST_VAR=hello"},
		Session: &SessionRef{
			ID:    "sess_jcode_99",
			Agent: "jcode",
		},
		OnChunk:     func(s string) { chunks = append(chunks, s) },
		OnLifecycle: func(ev LifecycleEvent) { phases = append(phases, ev.Phase+":"+ev.Message) },
		OnAttempt:   func(a Attempt) { attempts = append(attempts, a) },
	})
	if err != nil {
		t.Fatalf("Run: %v", err)
	}

	if res.Text != "All good" {
		t.Fatalf("Text = %q, want %q", res.Text, "All good")
	}
	if res.Provider != "jcode" || res.Model != "claude-opus-4-6" || res.ModelProvider != "claude" {
		t.Fatalf("metadata = provider:%q model:%q modelProvider:%q", res.Provider, res.Model, res.ModelProvider)
	}
	if res.SessionID != "sess_jcode_99" || !res.Resumed {
		t.Fatalf("session = id:%q resumed:%v, want sess_jcode_99/true", res.SessionID, res.Resumed)
	}
	if !res.UsageReported || !res.CacheCreationReported || res.Usage.InputTokens != 1200 || res.Usage.OutputTokens != 34 || res.Usage.CacheReadTokens != 800 || res.Usage.CacheCreationTokens != 50 {
		t.Fatalf("usage = %+v reported:%v ccReported:%v", res.Usage, res.UsageReported, res.CacheCreationReported)
	}
	if !reflect.DeepEqual(chunks, []string{"All ", "good"}) {
		t.Fatalf("chunks = %v", chunks)
	}
	if len(attempts) != 1 || attempts[0].Agent != "jcode" || attempts[0].Err != nil {
		t.Fatalf("attempts = %+v", attempts)
	}

	rawArgs, err := os.ReadFile(argsFile)
	if err != nil {
		t.Fatal(err)
	}
	gotArgs := strings.Split(strings.TrimSuffix(string(rawArgs), "\n"), "\n")
	wantArgs := []string{
		"--quiet", "--no-update", "--no-selfdev",
		"--cwd", dir,
		"--resume", "sess_jcode_99",
		"--provider", "claude",
		"--model", "claude-opus-4-6",
		"run", "--ndjson", "--", "Verify changes",
	}
	if !reflect.DeepEqual(gotArgs, wantArgs) {
		t.Fatalf("argv = %v, want %v", gotArgs, wantArgs)
	}

	rawEnv, err := os.ReadFile(envFile)
	if err != nil {
		t.Fatal(err)
	}
	envText := string(rawEnv)
	for _, want := range []string{"GATE=1", "COMPACT=1", "CUSTOM=hello"} {
		if !strings.Contains(envText, want) {
			t.Errorf("child env missing %q; got:\n%s", want, envText)
		}
	}

	joinedPhases := strings.Join(phases, "\n")
	for _, want := range []string{"start:jcode started", "activity:jcode tool start: read", "activity:jcode tool done: read", "exit:jcode exited"} {
		if !strings.Contains(joinedPhases, want) {
			t.Errorf("lifecycle missing %q; got:\n%s", want, joinedPhases)
		}
	}
}

func TestJcodeAgent_Run_StructuredJSONOutput(t *testing.T) {
	schema := json.RawMessage(`{"type":"object","required":["verdict"],"properties":{"verdict":{"type":"string"}}}`)

	t.Run("valid fenced JSON after prose", func(t *testing.T) {
		dir := t.TempDir()
		promptFile := filepath.Join(dir, "prompt.txt")
		bin := writeFakeJcode(t, dir, `
eval "last=\$$#"
printf '%s' "$last" > '`+promptFile+`'
printf '%s\n' '{"type":"start","session_id":"sess_json_1","model":"gemini-2.5-flash","provider":"antigravity"}'
`+"printf '%s\\n' '{\"type\":\"done\",\"session_id\":\"sess_json_1\",\"model\":\"gemini-2.5-flash\",\"provider\":\"antigravity\",\"text\":\"Analysis complete.\\n```json\\n{\\\"verdict\\\":\\\"ok\\\"}\\n```\",\"usage\":{\"input_tokens\":50,\"output_tokens\":10,\"cache_read_input_tokens\":null,\"cache_creation_input_tokens\":null}}'\n")
		a := &jcodeAgent{bin: bin}
		res, err := a.Run(context.Background(), RunOpts{
			Prompt:     "Review diff",
			CWD:        dir,
			JSONSchema: schema,
		})
		if err != nil {
			t.Fatalf("Run: %v", err)
		}
		var parsed struct {
			Verdict string `json:"verdict"`
		}
		if err := json.Unmarshal(res.Output, &parsed); err != nil {
			t.Fatalf("unmarshal Output %q: %v", string(res.Output), err)
		}
		if parsed.Verdict != "ok" {
			t.Fatalf("verdict = %q, want ok", parsed.Verdict)
		}
		gotPrompt, err := os.ReadFile(promptFile)
		if err != nil {
			t.Fatal(err)
		}
		if !strings.Contains(string(gotPrompt), "no-mistakes final output contract") || !strings.Contains(string(gotPrompt), `"verdict"`) {
			t.Fatalf("prompt missing schema contract: %s", string(gotPrompt))
		}
	})

	t.Run("invalid JSON rejected as structured output rejection preserving usage and session", func(t *testing.T) {
		dir := t.TempDir()
		bin := writeFakeJcode(t, dir, `
printf '%s\n' '{"type":"start","session_id":"sess_bad_json","model":"m","provider":"p"}'
printf '%s\n' '{"type":"done","session_id":"sess_bad_json","model":"m","provider":"p","text":"{\"wrong\":1}","usage":{"input_tokens":42,"output_tokens":9,"cache_read_input_tokens":null,"cache_creation_input_tokens":null}}'
`)
		a := &jcodeAgent{bin: bin}
		res, err := a.Run(context.Background(), RunOpts{
			Prompt:     "Review diff",
			CWD:        dir,
			JSONSchema: schema,
		})
		if err == nil {
			t.Fatal("expected structured output error")
		}
		if !IsStructuredOutputRejected(err) {
			t.Fatalf("expected IsStructuredOutputRejected(err)=true, got: %v", err)
		}
		if res == nil || res.SessionID != "sess_bad_json" || !res.UsageReported || res.Usage.InputTokens != 42 {
			t.Fatalf("expected failed result with session & usage preserved, got %+v", res)
		}
	})
}

func TestJcodeAgent_Run_ErrorsRetriesAndQuotaExhaustion(t *testing.T) {
	origBackoff := transientBackoff
	transientBackoff = func(context.Context, int) error { return nil }
	t.Cleanup(func() { transientBackoff = origBackoff })

	t.Run("deduplicates matching stderr and NDJSON error", func(t *testing.T) {
		dir := t.TempDir()
		bin := writeFakeJcode(t, dir, `
printf '%s\n' '{"type":"start","session_id":"sess_e1","model":"m","provider":"OpenAI"}'
printf '%s\n' '{"type":"error","session_id":"sess_e1","model":"m","provider":"OpenAI","message":"auth token expired"}'
printf 'Error: auth token expired\n' >&2
exit 1
`)
		a := &jcodeAgent{bin: bin}
		res, err := a.Run(context.Background(), RunOpts{Prompt: "hi", CWD: dir})
		if err == nil {
			t.Fatal("expected error")
		}
		if strings.Count(err.Error(), "auth token expired") != 1 {
			t.Fatalf("expected deduplicated error message, got: %v", err)
		}
		if res == nil || res.SessionID != "sess_e1" {
			t.Fatalf("expected session id preserved on failure, got %+v", res)
		}
	})

	t.Run("zero exit with NDJSON error event fails", func(t *testing.T) {
		dir := t.TempDir()
		bin := writeFakeJcode(t, dir, `
printf '%s\n' '{"type":"error","session_id":"sess_e2","message":"provider rejected request"}'
`)
		a := &jcodeAgent{bin: bin}
		_, err := a.Run(context.Background(), RunOpts{Prompt: "hi", CWD: dir})
		if err == nil || !strings.Contains(err.Error(), "provider rejected request") {
			t.Fatalf("expected provider error, got %v", err)
		}
	})

	t.Run("quota exhaustion is terminal and not retried", func(t *testing.T) {
		dir := t.TempDir()
		countFile := filepath.Join(dir, "count")
		bin := writeFakeJcode(t, dir, `
echo x >> '`+countFile+`'
printf '%s\n' '{"type":"error","message":"insufficient_quota: plan limit reached"}'
exit 1
`)
		a := &jcodeAgent{bin: bin}
		_, err := a.Run(context.Background(), RunOpts{Prompt: "hi", CWD: dir})
		if err == nil {
			t.Fatal("expected error")
		}
		if !IsQuotaExhaustionError(err) {
			t.Fatalf("expected IsQuotaExhaustionError(err)=true, got: %v", err)
		}
		b, _ := os.ReadFile(countFile)
		if got := len(strings.Split(strings.TrimSpace(string(b)), "\n")); got != 1 {
			t.Fatalf("attempts = %d, want 1 (no retry on quota exhaustion)", got)
		}
	})

	t.Run("transient 429 error retries and succeeds", func(t *testing.T) {
		dir := t.TempDir()
		countFile := filepath.Join(dir, "count")
		bin := writeFakeJcode(t, dir, `
echo x >> '`+countFile+`'
n=$(wc -l < '`+countFile+`' | tr -d ' ')
if [ "$n" -eq 1 ]; then
  printf '%s\n' '{"type":"error","message":"HTTP 429 rate_limit_error"}'
  exit 1
fi
printf '%s\n' '{"type":"start","session_id":"sess_retry","model":"m","provider":"p"}'
printf '%s\n' '{"type":"done","session_id":"sess_retry","model":"m","provider":"p","text":"recovered","usage":{"input_tokens":10,"output_tokens":2,"cache_read_input_tokens":null,"cache_creation_input_tokens":null}}'
`)
		a := &jcodeAgent{bin: bin}
		var mu sync.Mutex
		var sawRetry bool
		res, err := a.Run(context.Background(), RunOpts{
			Prompt: "hi",
			CWD:    dir,
			OnLifecycle: func(ev LifecycleEvent) {
				mu.Lock()
				defer mu.Unlock()
				if ev.Phase == LifecyclePhaseRetry {
					sawRetry = true
				}
			},
		})
		if err != nil {
			t.Fatalf("Run: %v", err)
		}
		if res.Text != "recovered" {
			t.Fatalf("Text = %q, want recovered", res.Text)
		}
		if !sawRetry {
			t.Fatal("expected LifecyclePhaseRetry event")
		}
	})
}

func TestJcodeAgent_Run_ContextCancelTerminatesChild(t *testing.T) {
	dir := t.TempDir()
	bin := writeFakeJcode(t, dir, `
printf '%s\n' '{"type":"start","session_id":"sess_cancel","model":"m","provider":"p"}'
sleep 30
`)
	a := &jcodeAgent{bin: bin}
	ctx, cancel := context.WithTimeout(context.Background(), 200*time.Millisecond)
	defer cancel()
	_, err := a.Run(ctx, RunOpts{Prompt: "hi", CWD: dir})
	if err == nil {
		t.Fatal("expected cancellation error")
	}
}

// TestJcodeAgent_LiveSmoke exercises the real `jcode` binary on PATH when
// opted in via NO_MISTAKES_LIVE_JCODE=1. Optional NO_MISTAKES_LIVE_JCODE_PROVIDER
// and NO_MISTAKES_LIVE_JCODE_MODEL select the provider/model under test.
func TestJcodeAgent_LiveSmoke(t *testing.T) {
	if os.Getenv("NO_MISTAKES_LIVE_JCODE") == "" {
		t.Skip("set NO_MISTAKES_LIVE_JCODE=1 to run against a real jcode binary")
	}

	var extraArgs []string
	if provider := strings.TrimSpace(os.Getenv("NO_MISTAKES_LIVE_JCODE_PROVIDER")); provider != "" {
		extraArgs = append(extraArgs, "--provider", provider)
	}
	var profile agentcfg.Profile
	if model := strings.TrimSpace(os.Getenv("NO_MISTAKES_LIVE_JCODE_MODEL")); model != "" {
		profile.Model = model
	}

	ag, err := NewWithOptions(types.AgentJcode, "jcode", extraArgs, Options{Profile: profile})
	if err != nil {
		t.Fatalf("NewWithOptions(jcode): %v", err)
	}
	defer ag.Close()

	workDir := t.TempDir()
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Minute)
	defer cancel()

	var chunks []string
	res1, err := ag.Run(ctx, RunOpts{
		Prompt:  "Remember the token JCODE_LIVE_TOKEN_42 and reply with only OK.",
		CWD:     workDir,
		OnChunk: func(s string) { chunks = append(chunks, s) },
	})
	if err != nil {
		t.Fatalf("live turn 1 failed: %v", err)
	}
	if strings.TrimSpace(res1.Text) == "" {
		t.Fatal("live turn 1 returned empty text")
	}
	if res1.SessionID == "" {
		t.Fatal("live turn 1 returned empty session_id")
	}
	if !res1.UsageReported || res1.Usage.InputTokens <= 0 || res1.Usage.OutputTokens <= 0 {
		t.Fatalf("live turn 1 missing usage: reported=%v usage=%+v", res1.UsageReported, res1.Usage)
	}
	if len(chunks) == 0 {
		t.Fatal("live turn 1 streamed zero text chunks")
	}
	t.Logf("turn 1: session=%s model=%s/%s text=%q usage=%+v", res1.SessionID, res1.ModelProvider, res1.Model, res1.Text, res1.Usage)

	res2, err := ag.Run(ctx, RunOpts{
		Prompt:  "What token did I ask you to remember? Reply with only that token.",
		CWD:     workDir,
		Session: &SessionRef{ID: res1.SessionID, Agent: "jcode"},
	})
	if err != nil {
		t.Fatalf("live resume turn failed: %v", err)
	}
	if !res2.Resumed || res2.SessionID != res1.SessionID {
		t.Fatalf("live resume metadata = resumed:%v id:%q, want true/%q", res2.Resumed, res2.SessionID, res1.SessionID)
	}
	if !strings.Contains(res2.Text, "JCODE_LIVE_TOKEN_42") {
		t.Fatalf("live resume turn did not retain context; got %q", res2.Text)
	}
	t.Logf("turn 2 (resumed): session=%s resumed=%v text=%q", res2.SessionID, res2.Resumed, res2.Text)

	schema := json.RawMessage(`{"type":"object","required":["status"],"properties":{"status":{"type":"string","enum":["ok"]}}}`)
	res3, err := ag.Run(ctx, RunOpts{
		Prompt:     `Respond with status "ok".`,
		CWD:        workDir,
		JSONSchema: schema,
	})
	if err != nil {
		t.Fatalf("live structured turn failed: %v", err)
	}
	var parsed struct {
		Status string `json:"status"`
	}
	if err := json.Unmarshal(res3.Output, &parsed); err != nil {
		t.Fatalf("unmarshal structured output %q: %v", string(res3.Output), err)
	}
	if parsed.Status != "ok" {
		t.Fatalf("structured status = %q, want ok", parsed.Status)
	}
	t.Logf("turn 3 (structured): output=%s", string(res3.Output))
}
