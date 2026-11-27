package agent

import (
	"bufio"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"os/exec"
	"strings"
	"sync"

	"github.com/kunchenguid/no-mistakes/internal/shellenv"
)

const jcodeScannerMaxTokenSize = 256 * 1024 * 1024

// jcodeAgent spawns the Jcode CLI in headless NDJSON streaming mode for each
// invocation (`jcode --quiet --no-update --no-selfdev ... run --ndjson -- <prompt>`).
type jcodeAgent struct {
	subprocessContext
	bin       string
	extraArgs []string
}

func (a *jcodeAgent) Name() string { return "jcode" }

func (a *jcodeAgent) ReportsAgentAttempts() bool { return true }

// SupportsSessionResume reports Jcode's durable native session capability:
// NDJSON start/done events carry session_id, and `--resume <id>` reopens that
// session in headless `jcode run`.
func (a *jcodeAgent) SupportsSessionResume() bool { return true }

// NeutralizesGateInstructions deliberately fails closed. Jcode loads project
// instruction files (./AGENTS.md, ./.jcode/system-prompt.md,
// ./.jcode/prompt-overlay.md) and has no verified CLI flag to suppress them, so
// it must be refused when trusted disable_project_settings is enabled.
func (a *jcodeAgent) NeutralizesGateInstructions() bool { return false }

func (a *jcodeAgent) Run(ctx context.Context, opts RunOpts) (*Result, error) {
	return runWithRetry(ctx, "jcode", opts, claudeMaxRetries, classifyTransient, nil, func() (*Result, error) {
		return a.runOnce(ctx, opts)
	})
}

func (a *jcodeAgent) Close() error { return nil }

// buildArgs constructs the jcode CLI argv. Global wrapper flags and any
// operator extraArgs (such as --provider or --model from agent_config /
// agent_args_override) precede the `run` subcommand; `--` terminates flags so
// prompts beginning with `-` are always parsed as the positional message.
func (a *jcodeAgent) buildArgs(cwd, prompt, sessionID string) []string {
	args := make([]string, 0, len(a.extraArgs)+11)
	args = append(args,
		"--quiet",
		"--no-update",
		"--no-selfdev",
	)
	if cwd != "" {
		args = append(args, "--cwd", cwd)
	}
	if sessionID != "" {
		args = append(args, "--resume", sessionID)
	}
	args = append(args, a.extraArgs...)
	args = append(args, "run", "--ndjson", "--", prompt)
	return args
}

// buildJcodePrompt appends a JSON-output contract to the prompt when a schema
// is provided. Jcode has no native --json-schema flag, so we inline the schema
// and validate the final text with finalizeTextResult.
func buildJcodePrompt(prompt string, schema json.RawMessage) string {
	if len(schema) == 0 {
		return prompt
	}
	pretty, err := json.MarshalIndent(json.RawMessage(schema), "", "  ")
	if err != nil {
		pretty = []byte(schema)
	}
	return prompt + "\n\n## no-mistakes final output contract\n\n" +
		"When the task is complete, your final assistant response must be only valid JSON matching this JSON Schema. " +
		"Do not wrap it in Markdown fences. Do not include prose before or after the JSON object.\n\n" +
		string(pretty)
}

func (a *jcodeAgent) runOnce(ctx context.Context, opts RunOpts) (*Result, error) {
	bin := a.bin
	if bin == "" {
		bin = "jcode"
	}
	requestedSession := ""
	if opts.Session != nil {
		requestedSession = opts.Session.ID
	}
	prompt := buildJcodePrompt(opts.Prompt, opts.JSONSchema)
	args := a.buildArgs(opts.CWD, prompt, requestedSession)

	cmd := exec.CommandContext(ctx, bin, args...)
	cmd.Dir = opts.CWD
	cmd.Env = a.gitSafeEnv(opts.CWD, opts.Env)
	shellenv.ConfigureShellCommand(cmd)

	started, err := startNativeAgentCommand(cmd, nativeAgentActivityObserver(opts, "jcode"), opts.RequireCompletedChildren)
	if err != nil {
		return nil, fmt.Errorf("jcode start: %w", err)
	}
	defer started.closePipes()
	pid := started.pid()
	emitAgentStarted(opts, "jcode", pid)

	var stderrBuf []byte
	var stderrWG sync.WaitGroup
	stderrWG.Add(1)
	go func() {
		defer stderrWG.Done()
		stderrBuf, _ = io.ReadAll(started.stderr)
	}()

	pp := &jcodeParser{
		onChunk:     opts.OnChunk,
		onLifecycle: opts.OnLifecycle,
		pid:         pid,
	}
	if err := pp.parse(ctx, started.stdout); err != nil {
		err = started.waitAfterParseError(err)
		if !started.closedByWaitDelay(err) || !pp.doneReceived || pp.errorMessage != "" {
			stderrWG.Wait()
			retErr := fmt.Errorf("jcode parse events: %w", err)
			emitAgentExited(opts, "jcode", pid, retErr)
			return pp.failedResult(), retErr
		}
	}

	waitErr := started.waitKeepingResult(pp.doneReceived && pp.errorMessage == "")
	stderrWG.Wait()
	if waitErr != nil {
		detail := jcodeErrorDetail(pp.errorMessage, string(stderrBuf))
		retErr := fmt.Errorf("jcode exited: %w", waitErr)
		if detail != "" {
			retErr = fmt.Errorf("jcode exited: %w: %s", waitErr, detail)
		}
		emitAgentExited(opts, "jcode", pid, retErr)
		return pp.failedResult(), retErr
	}

	if pp.errorMessage != "" {
		retErr := fmt.Errorf("jcode reported error: %s", pp.errorMessage)
		emitAgentExited(opts, "jcode", pid, retErr)
		return pp.failedResult(), retErr
	}

	text := pp.finalText()
	res, err := finalizeTextResult("jcode", text, opts.JSONSchema, pp.usage)
	if res == nil && err != nil {
		res = pp.failedResult()
	}
	if res != nil {
		res.Provider = "jcode"
		res.Model = pp.model
		res.ModelProvider = pp.modelProvider
		if pp.sessionID != "" {
			res.SessionID = pp.sessionID
			res.Resumed = requestedSession != "" && requestedSession == pp.sessionID
		}
	}
	emitAgentExited(opts, "jcode", pid, err)
	return res, err
}

func jcodeErrorDetail(eventErr, stderr string) string {
	eventErr = strings.TrimSpace(eventErr)
	stderr = strings.TrimSpace(stderr)
	if eventErr == "" {
		return stderr
	}
	if stderr == "" {
		return eventErr
	}
	// jcode prints `Error: <message>` on stderr duplicating the NDJSON error event.
	if strings.Contains(stderr, eventErr) {
		return eventErr
	}
	if strings.Contains(eventErr, stderr) {
		return eventErr
	}
	return eventErr + "; " + stderr
}

type jcodeParser struct {
	onChunk     func(string)
	onLifecycle func(LifecycleEvent)
	pid         int

	streamText    strings.Builder
	doneText      string
	doneReceived  bool
	sessionID     string
	model         string
	modelProvider string
	usage         TokenUsage
	errorMessage  string
}

// jcodeEventEnvelope carries the common metadata fields shared across
// `jcode run --ndjson` events. Event-specific payloads are decoded per type so
// fields whose JSON types differ across events (for example `output` is a
// string on `tool_done` and an integer on `tokens`) never collide.
type jcodeEventEnvelope struct {
	Type      string `json:"type"`
	SessionID string `json:"session_id,omitempty"`
	Model     string `json:"model,omitempty"`
	Provider  string `json:"provider,omitempty"`
}

type jcodeTextEvent struct {
	Text string `json:"text,omitempty"`
}

type jcodeToolEvent struct {
	ID   string `json:"id,omitempty"`
	Name string `json:"name,omitempty"`
}

type jcodeTokensEvent struct {
	Input              int  `json:"input,omitempty"`
	Output             int  `json:"output,omitempty"`
	CacheReadInput     *int `json:"cache_read_input,omitempty"`
	CacheCreationInput *int `json:"cache_creation_input,omitempty"`
}

type jcodeDoneEvent struct {
	Text  string      `json:"text,omitempty"`
	Usage *jcodeUsage `json:"usage,omitempty"`
}

type jcodeErrorEvent struct {
	Message string `json:"message,omitempty"`
	Text    string `json:"text,omitempty"`
}

type jcodeUsage struct {
	InputTokens              int  `json:"input_tokens"`
	OutputTokens             int  `json:"output_tokens"`
	CacheReadInputTokens     *int `json:"cache_read_input_tokens"`
	CacheCreationInputTokens *int `json:"cache_creation_input_tokens"`
}

func (p *jcodeParser) parse(ctx context.Context, r io.Reader) error {
	scanner := bufio.NewScanner(r)
	scanner.Buffer(make([]byte, 0, 64*1024), jcodeScannerMaxTokenSize)

	for scanner.Scan() {
		select {
		case <-ctx.Done():
			return ctx.Err()
		default:
		}

		line := scanner.Bytes()
		if len(line) == 0 {
			continue
		}

		var env jcodeEventEnvelope
		if err := json.Unmarshal(line, &env); err != nil {
			continue // skip non-JSON chatter
		}
		p.handleEvent(&env, line)
	}

	return scanner.Err()
}

func (p *jcodeParser) handleEvent(env *jcodeEventEnvelope, raw []byte) {
	if env.SessionID != "" {
		p.sessionID = env.SessionID
	}
	if env.Model != "" {
		p.model = env.Model
	}
	if env.Provider != "" {
		p.modelProvider = env.Provider
	}

	switch env.Type {
	case "text_delta":
		var ev jcodeTextEvent
		if err := json.Unmarshal(raw, &ev); err != nil {
			return
		}
		if ev.Text != "" {
			p.streamText.WriteString(ev.Text)
			if p.onChunk != nil {
				p.onChunk(ev.Text)
			}
		}

	case "text_replace":
		var ev jcodeTextEvent
		if err := json.Unmarshal(raw, &ev); err != nil {
			return
		}
		p.streamText.Reset()
		p.streamText.WriteString(ev.Text)
		if ev.Text != "" && p.onChunk != nil {
			p.onChunk(ev.Text)
		}

	case "tool_start":
		var ev jcodeToolEvent
		if err := json.Unmarshal(raw, &ev); err != nil {
			return
		}
		if p.onLifecycle != nil && ev.Name != "" {
			p.onLifecycle(LifecycleEvent{
				Agent:   "jcode",
				Phase:   LifecyclePhaseActivity,
				PID:     p.pid,
				Message: "jcode tool start: " + ev.Name,
			})
		}

	case "tool_done":
		var ev jcodeToolEvent
		if err := json.Unmarshal(raw, &ev); err != nil {
			return
		}
		if p.onLifecycle != nil && ev.Name != "" {
			p.onLifecycle(LifecycleEvent{
				Agent:   "jcode",
				Phase:   LifecyclePhaseActivity,
				PID:     p.pid,
				Message: "jcode tool done: " + ev.Name,
			})
		}

	case "tokens":
		var ev jcodeTokensEvent
		if err := json.Unmarshal(raw, &ev); err != nil {
			return
		}
		u := TokenUsage{
			InputTokens:  ev.Input,
			OutputTokens: ev.Output,
			Reported:     true,
		}
		if ev.CacheReadInput != nil {
			u.CacheReadTokens = *ev.CacheReadInput
		}
		if ev.CacheCreationInput != nil {
			u.CacheCreationTokens = *ev.CacheCreationInput
			u.CacheCreationReported = true
		}
		p.usage = u

	case "done":
		var ev jcodeDoneEvent
		if err := json.Unmarshal(raw, &ev); err != nil {
			return
		}
		p.doneReceived = true
		p.doneText = ev.Text
		if ev.Usage != nil {
			u := TokenUsage{
				InputTokens:  ev.Usage.InputTokens,
				OutputTokens: ev.Usage.OutputTokens,
				Reported:     true,
			}
			if ev.Usage.CacheReadInputTokens != nil {
				u.CacheReadTokens = *ev.Usage.CacheReadInputTokens
			}
			if ev.Usage.CacheCreationInputTokens != nil {
				u.CacheCreationTokens = *ev.Usage.CacheCreationInputTokens
				u.CacheCreationReported = true
			}
			p.usage = u
		}

	case "error":
		var ev jcodeErrorEvent
		if err := json.Unmarshal(raw, &ev); err != nil {
			return
		}
		if msg := firstNonEmpty(ev.Message, ev.Text); msg != "" {
			p.errorMessage = msg
		}
	}
}

func (p *jcodeParser) finalText() string {
	if p.doneText != "" {
		return p.doneText
	}
	return p.streamText.String()
}

func (p *jcodeParser) failedResult() *Result {
	res := failedResult(p.usage, p.sessionID)
	if res != nil {
		res.Provider = "jcode"
		res.Model = p.model
		res.ModelProvider = p.modelProvider
	}
	return res
}
