# TOML Schema

The native deployment file defines the LLM clients, targets, and routes that a
Switchyard server serves. It is read by `switchyard-server --config`.

Validate a file without starting the server:

```bash
switchyard-server --config routes.toml --dry-run
```

## Minimal Example

```toml
schema_version = 1

[llm_clients.openrouter]
format = "openai_chat"
base_url = "https://openrouter.ai/api/v1"
api_key_env = "OPENROUTER_API_KEY"

[targets.strong]
id = "anthropic/claude-sonnet-4.5"
llm_client = "openrouter"

[routes.default]
id = "switchyard"
type = "passthrough"
target = "strong"
```

`schema_version` must be `1`. Table names under `llm_clients`, `targets`, and
`routes` are local references; clients send the route's `id` as the model name.

The optional top-level `fallback_client` names an entry under `[llm_clients]`. When set, any HTTP
method and path not implemented by Switchyard is forwarded through that client without translating
the path, query string, body, response, or model identifier. The fallback client does not need a
target. Only its `base_url` is used: caller end-to-end headers are forwarded, hop-by-hop headers are
removed, and configured API keys, extra headers, format, and retries are not applied. When omitted,
unmatched paths return `404`.

The optional top-level `default_route` names an entry under `[routes]` that serves any
model id matching no route. Without it an unrecognized model is a `404 model_not_found`, so
every id a client might send has to be enumerated up front. It changes resolution only:
`GET /v1/models` still advertises the configured ids, so a default route never makes the
gateway claim it serves every model in existence. Inside the NeMo Relay plugin, model
*ownership* likewise stays exact — a default route means "serve unmatched models I am
given", not "claim every model on the deployment".

```toml
default_route = "main"   # names [routes.main]
```

## Discovered models

A model server that you load different models into does not need its model named in
the config. Mark its target `discover = true` and publish it with a
`[discovered_routes.<name>]` entry. The server reads the first model in the endpoint's
`GET /v1/models` list when it starts and every `interval_secs` after that. The route's
`id`, its `display_name` (the listed `name`) and its `context_window` (the listed
`context_length`) follow what the endpoint serves. `GET /v1/models` changes with it,
without a restart or reload.

```toml
[discovery]                      # optional
interval_secs = 30               # default 30
state_file = "/var/lib/switchyard/discovered.json"

[targets.box_a]
llm_client = "box_a"
discover = true                  # no id: the endpoint supplies it

[targets.box_b]
llm_client = "box_b"
discover = true

[discovered_routes.box_a]
target = "box_a"
role = "main"
description = "{name} on box A"  # {name} and {id} are filled in from the endpoint

[discovered_routes.box_b]
target = "box_b"
role = "main"
```

- **Same model on several endpoints.** Entries whose targets serve the same ID become
  one route. Each session stays on one of its targets, so that server's prompt cache is
  reused. The other targets are the session's fallbacks. A request with no session ID is
  placed by its first user message.
- **Settings.** An entry takes the route settings other than `id`, `type` and `targets`
  (`role`, `description`, `strip_attribution`, `vision`, and so on). `display_name` and
  `context_window` set here replace the endpoint's values. Entries are read in name
  order. A pooled route takes the settings of its first entry. A `role` goes to the
  first route that claims it, and a later route with the same role is listed without one.
- **An endpoint that does not answer** keeps the model it last served, so its route
  stays listed. `state_file` carries that across a restart. Without a last-served model,
  the entry publishes no route until the endpoint answers.
- **`default_route`** may name an entry. It follows the entry into a pooled route, and
  is unset while the entry publishes no route. A client that still sends a model ID an
  endpoint no longer serves reaches the default route.
- **Fixed routes** may call a discovered target. The target's `id` is the served model;
  until the endpoint is first read it is the configured `id`, or the target's name.
  A fixed route keeps its ID if an endpoint serves a model with the same ID.

`schema_version`, `[targets]`, and `[routes]` must all be present, even when a
route reaches no upstream. A file without a `[targets]` table is rejected with
`missing field targets`; an empty `[targets]` table satisfies it.
`[llm_clients]` defaults to empty and may be omitted.

## `[llm_clients.<name>]`

| Key | Required | Default | Meaning |
|---|:---:|---|---|
| `format` | Yes | — | `openai_chat`, `openai_responses`, or `anthropic_messages`, or a list of them for a server that speaks several. The first is the default. See below. |
| `base_url` | Yes | — | Upstream base URL. |
| `context_discovery` | No | unset | Set to `"llama_cpp"` to enable `/props` context discovery for VGR efficient targets. Disabled when unset. An explicit route `context_window` takes precedence. |
| `api_key_env` | No | unset | Name of the environment variable holding the key. Omit to send no authentication. |
| `forward_auth` | No | `false` | Forward the caller's provider credential and application headers. A route's forwarding clients must use one credential family unless they all use the same scheme, host, and port, such as one LLM gateway. |
| `extra_headers` | No | `{}` | Custom HTTP headers sent to the model server. Set credentials with `api_key_env` or `forward_auth`; the server rejects headers owned by the selected auth mode. Header names are case-insensitive. Configured values replace caller values for the same name. |
| `responses_reasoning` | No | `"auto"` | Responses reasoning replay: `"auto"`, `"preserve_encrypted"`, `"preserve_plaintext"`, or `"drop"`. Only valid for `openai_responses`. |
| `sampling` | No | `"provider"` | How sampling parameters are written for this server: `"provider"` or `"verbatim"`. Valid for every `format`. |
| `anthropic_body` | No | `"provider"` | How an encoded Anthropic Messages body is finished for this server: `"provider"` or `"verbatim"`. Has an effect only for `anthropic_messages`. |
| `fallback_on_rate_limit` | No | `true` | Try another completion candidate after an upstream HTTP 429 exhausts retries. Set to `false` to return the 429 instead. |
| `max_retries` | No | `2` | Retry budget, `0`–`10`. |
| `failure_cooldown_ms` | No | `5000` (5 seconds) | Skip a backend for this many milliseconds after an exhausted transient completion failure. Zero disables it. |
| `timeout_ms` | No | unset | Deadline in milliseconds for all attempts, retry delays, and the complete response, including stream reads. Must be at least `1`. Unset leaves the wait unbounded. |

For `openai_responses`, `responses_reasoning` controls replay of reasoning
history. Most configurations should leave it unset. The values are:

- `"auto"` (default): choose per request from the target that serves it,
  including fallback targets. Targets on `api.openai.com` or `*.openai.azure.com`
  use `"preserve_encrypted"`. On other hosts, such as a shared gateway or proxy,
  the choice comes from the last `/`-separated part of the target `id`. Names that
  start with `gpt-` (except `gpt-oss`) or `codex-`, and o-series names such as
  `o3` or `o4-mini`, use `"preserve_encrypted"`. All other targets use
  `"preserve_plaintext"`.
- `"preserve_encrypted"`: keep reasoning items with non-empty `encrypted_content`
  or a stored reasoning `id`, and empty their `content`. ID-only reasoning is
  removed when the request sets `store: false`. Switchyard's translated Anthropic
  reasoning and plaintext-only reasoning are removed. OpenAI needs this.
- `"preserve_plaintext"`: keep `summary` and `content` text unchanged and in place,
  for any `store` value. Remove non-empty `encrypted_content`, because Switchyard
  cannot tell which provider issued it. An item left with no text is removed. An
  ID-only item is kept unless the request sets `store: false`.
- `"drop"`: remove all reasoning items. Use it for a backend, such as llama.cpp,
  that rejects reasoning from other providers.

All modes keep messages, tool calls and tool results. Set an explicit value when
`"auto"` picks the wrong mode, for example an Azure OpenAI deployment with a custom
name behind a gateway. The setting is rejected on other client formats, even
when no target uses the client.

`sampling` controls how `temperature` and `top_k` are written in requests to
this server. The values are:

- `"provider"` (default): follow the hosted provider of the client's `format`.
  A temperature is rescaled between the caller's range and the server's
  (Anthropic `0.0–1.0`, OpenAI `0.0–2.0`), so an Anthropic `0.3` reaches an
  `openai_chat` server as `0.6`. An `anthropic_messages` server receives no
  `temperature`; refer to
  [Anthropic temperature](protocols/llm_requests.md#generation-settings). `top_k` is
  written only for an Anthropic caller on an `anthropic_messages` server.
- `"verbatim"`: the server reads sampling values the same way on every endpoint,
  as a self-hosted model server with both OpenAI and Anthropic endpoints does.
  It receives the `temperature` number the caller sent, in any caller format:
  never rescaled, never omitted, and `0` stays `0`. A caller's `top_k` is also
  written for every `format`. A request without a temperature is sent without
  one. No `lossy_conversion` diagnostic is recorded for temperature. A request
  that Switchyard builds itself, or whose temperature an algorithm changed, has
  no caller number, and its temperature is written as it stands, without
  rescaling.

```toml
[llm_clients.local]
format = "anthropic_messages"
base_url = "http://model-server.internal:8000"
sampling = "verbatim"
```

Leave `sampling` unset for a hosted provider. An unknown value is rejected when
the server loads.

`anthropic_body` controls two rewrites Switchyard applies to every request body it
sends to an `anthropic_messages` server, after encoding it and whether or not the
caller's own body is replayed. The values are:

- `"provider"` (default): follow Anthropic's hosted API. A `cache_control` marker
  (the caller's top-level policy, else `{"type":"ephemeral"}`) is added to the
  final caller block when the body carries fewer than four, and a string message
  `content` it lands on becomes a one-block array. Replayed `thinking` blocks with
  no `signature`, such as those Switchyard translates from an OpenAI-format
  server's reasoning, are removed, and a message left with no blocks gets an
  empty string `content`.
- `"verbatim"`: neither rewrite. For a self-hosted model server that caches prompt
  prefixes itself and ignores `cache_control`, and whose chat template replays
  earlier reasoning: removing a thinking block changes the prompt the server
  renders from the one it generated, which costs its prefix cache and the
  model's own reasoning.

```toml
[llm_clients.local]
format = "anthropic_messages"
base_url = "http://model-server.internal:8000"
anthropic_body = "verbatim"
```

Leave `anthropic_body` unset for Anthropic, Bedrock and other hosted providers.
An unknown value is rejected when the server loads.

A server that speaks more than one format can list them all. A request in a listed
format goes to that format's endpoint unchanged, apart from the `model` field. A
request in any other format is translated into the first one. The other settings
apply to every listed format; `anthropic_body` affects only Anthropic requests.

```toml
[llm_clients.local]
format = ["anthropic_messages", "openai_chat", "openai_responses"]
base_url = "http://model-server.internal:8000/v1"
anthropic_body = "verbatim"
```

End `base_url` with `/v1` so every endpoint resolves: `/v1/messages`,
`/v1/chat/completions` and `/v1/responses`. Before sending a request to a format
other than the first, Switchyard checks that the server has its endpoint by
posting an empty JSON object to it. A 404, 405 or 501 status, or no answer,
means the server lacks it; any other status means it has it. Requests in that
format are then translated into the first format. The result is kept for one
minute. A list may not repeat a format, and a client with `forward_auth` takes
a single format.

The TOML never contains the secret itself. `api_key_env` names a variable that
must exist and be non-empty when the server loads.

Cooldown is enabled by default for 5 seconds. Set `failure_cooldown_ms = 0` to disable it.
The cooldown starts after retries are exhausted.

`failure_cooldown_ms` tracks transport failures, timeouts, HTTP 408/429, and 5xx
responses after retries. State is shared across callers per model within the client,
including callers using forwarded credentials. With `forward_auth = true`, HTTP 429
triggers request-local retries and, by default, fallback; other callers keep trying the model.
For shared credentials, HTTP 429 also triggers cooldown by default. During cooldown,
ordered fallback tries the next candidate. A terminal cooldown error returns HTTP
503. Calls resume together after expiry. Auxiliary calls and errors after a stream
is returned leave cooldown state unchanged.

When retries are exhausted, Switchyard returns the upstream error with its
`Retry-After`, `retry-after-ms`, and `x-should-retry` headers from the last attempt.

With `fallback_on_rate_limit = false`, HTTP 429 does not start cooldown, so later
requests can receive the upstream response too. Retry budgets and deadlines still
apply. Other errors keep their existing fallback and cooldown behavior. This option
controls completion candidates; judge and advisor error recovery is unchanged.

`timeout_ms` applies separately to every call through the client, including judge
verdicts and answers. To give a judge a short deadline without limiting the
answering models, put the judge on its own `[llm_clients]` entry; two entries may
share a `base_url`. When an answer deadline expires, the server returns `504`.
If the final answer has already started streaming, the
server sends a framed error and ends the stream without a success marker.

The Rust runner collects streams used during routing before the algorithm
continues, preserving provider events for replay. After the configured retries,
an HTTP client failure stops routing unless the call enables recovery.
Capability classifiers, direct classifiers, and advisor gates default to
`fail_open = true`. A capability classifier routes to the capable tier on judge
failures, including deadlines. A direct classifier routes to its
`default_target`. An advisor returns the buffered executor turn when its consult
fails.
Set `fail_open = false` to stop the request on these failures.
Answer calls keep their usual error behavior.

Set `forward_auth = true` to use each caller's credential instead of a
server-owned key:

```toml
[llm_clients.claude]
format = "anthropic_messages"
base_url = "https://api.anthropic.com"
forward_auth = true
```

`forward_auth` cannot be combined with `api_key_env`. OpenAI clients forward
`authorization`, `chatgpt-account-id`, and `x-openai-fedramp`. Anthropic clients
forward `authorization` or `x-api-key`; for Claude subscription OAuth, they also
forward `oauth-*` values from `anthropic-beta` and remove all other inbound beta
values.

This setting gives `base_url` the caller's login. Enable it only when that
upstream should receive the credential, and use HTTPS unless the upstream runs
on loopback. Other application headers are preserved and may contain
provider-specific credentials. Forwarding clients do not follow HTTP redirects.

A forwarded credential belongs to the service that issued it. A ChatGPT login,
for example, must never reach Anthropic. So all forwarding clients in a route,
including classifier and judge targets, must use one credential family: OpenAI
(`openai_chat` and `openai_responses` clients, which serve Chat Completions and
Responses callers) or Anthropic (`anthropic_messages` clients, which serve
Messages callers).

The exception is one host that serves both formats, such as an LLM gateway that
accepts each caller's gateway key on its OpenAI and Anthropic endpoints. A route
may mix the two families when all of its forwarding clients use the same scheme,
host, and port in `base_url`; the path may differ:

```toml
[llm_clients.gateway_responses]
format = "openai_responses"
base_url = "https://gateway.example.com/v1"
forward_auth = true

[llm_clients.gateway_messages]
format = "anthropic_messages"
base_url = "https://gateway.example.com"
forward_auth = true
```

Such a route serves Chat Completions and Responses callers and forwards the
caller's bearer token to every forwarding client. The server returns `400` without
calling an upstream when a caller uses an API that the route does not serve.

These limits apply only to forwarded credentials. A client with `api_key_env`
sends the server's own key, so a route can mix formats and providers through
such clients.

Each model in `GET /v1/stats` also carries a `ttfb` histogram: time to the first
decoded event, recorded for **streamed responses only**. It is kept apart from
`model_call_latency` because blending them hides a prefix-cache miss, which
shows up as a large TTFB at an otherwise normal streaming rate. A `ttfb` count of
`0` means no streamed response has been served, not that the first token was
instant. The same measurement is exported as the `switchyard.ttfb_ms` histogram,
labelled by `selected_model` and `upstream`.

`GET /v1/stats` reports per-upstream attribution under `upstreams`, keyed by the
`[llm_clients.<name>]` name: `calls` for answer calls a box served and `errors`
for ones it failed. This is distinct from `models`, which reports what was
*asked for* -- the two diverge on any fallback, where the box that served is not
the box that was selected.

`GET /v1/upstreams` probes every configured backend for live TCP reachability:
each `[llm_clients.*]` `base_url`, plus the `[embeddings.*]`, `[rerank.*]`, and
`[search.*]` `base_url`s and each `[cache.*]` `url`. Every entry carries its
`kind` (`llm_client`, `embeddings`, `rerank`, `search`, or `cache`), its config
name, the probed URL as `base_url`, `reachable`, `probe_ms`, and an `error` when
it fails. A `redis://host:port[/db]` cache URL probes its host and port; the
port defaults to `6379`. Probes are connect-and-close (no model call, no
credentials, no tokens) and run concurrently, so the endpoint costs one timeout
at worst however many upstreams are down. A refused connect returns
immediately; a black-holed host is reported as `no response within 1000ms`, so
the two are distinguishable.

## `[targets.<name>]`

| Key | Required | Default | Meaning |
|---|:---:|---|---|
| `id` | Yes | — | Exact model ID sent upstream. |
| `llm_client` | Yes | — | Key under `[llm_clients]`. |
| `system_prompt` | No | unset | System prompt prepended when this target serves a completion. |
| `extra_body` | No | `{}` | Values merged into the upstream request when the request does not already set that key. |
| `omit_body_fields` | No | `[]` | Top-level fields removed from every request body that Switchyard sends to this target. Switchyard removes them after it translates the request to the LLM client's `format`, so use that format's field names, for example `reasoning_effort` on `openai_chat` or `reasoning` on `openai_responses`. Switchyard applies `extra_body` and `reasoning_effort` after the removal, so either can set a removed field again. |
| `reasoning_effort` | No | unset | Reasoning effort forced on every request to this target, replacing the value the caller sent (`reasoning.effort` on `openai_responses`, `reasoning_effort` on `openai_chat`, `output_config.effort` on `anthropic_messages`, which accepts `low`, `medium`, `high`, `xhigh`, or `max`). Use it to run one target at a different effort than the client asked for, for example a strong tier at `max` behind a client that sends `high`. |
| `media` | No | unset | Requires the `media` Cargo feature. Per-target image resizing, video format, frame sampling, and preparation limits. See the [media settings](../../crates/libsy-llm-client/MEDIA.md). |

Switchyard routes on target names, so several targets may share one `id`. Each target keeps its
own `llm_client`, `system_prompt`, `extra_body`, `omit_body_fields`, `reasoning_effort`, and `media`. For
example, one route can run the same model at two efforts:

```toml
[targets.capable]
id = "gpt"
llm_client = "openai"
reasoning_effort = "max"

[targets.efficient]
id = "gpt"
llm_client = "openai"
reasoning_effort = "medium"
```

Responses, the `x-model-router-selected-model` header, and the routing log `model` field name the
target's `id`. Existing model metric labels and the `models` keys in `/v1/stats` and
`/v1/routing/session-stats` also use provider IDs. Targets sharing a provider model contribute
to one model aggregate.

Both stats endpoints add a separate `targets` breakdown keyed by TOML target name. Each entry
includes `model`, configured `reasoning_effort` (or `null`), and that target's counters. The
process stats also include `classifier.targets` for routing-time calls. Totals count each call
once; the model and target breakdowns are two views of those calls. Routing log rows retain
`model` and `target`, and include `reasoning_effort` when configured. Older rows without a
target still contribute to model totals.

Each selected or fallback target is prepared from the routed request independently. A prompt
configured for one target is therefore not carried into another target's fallback request.
Judge-only, classifier-only, and reviewer-only targets are not completion destinations and do not
receive this prompt.

Escalation's weak target and Advisor's executor produce a candidate response while routing, so
their target prompt is applied to that call. A prompted target in either role cannot also be that
route's judge or reviewer; Switchyard rejects that configuration when it loads.
Token-count requests do not apply target system prompts.

## `[decision_clients.<name>]`

Decision clients serve typed judgments for routing classifiers.

| Key | Required | Meaning |
|---|:---:|---|
| `format` | Yes | `system_one` or `openai_decisions`. |
| `endpoint` | Yes | Full API URL, including the endpoint path. |
| `api_key_env` | Yes | Environment variable holding a non-empty API key. |
| `timeout_ms` | Yes | Request and response deadline in milliseconds; must be at least `1`. |

For [OpenAI Decisions](https://developers.openai.com/api/docs/guides/decisions):

```toml
[decision_clients.decisions]
format = "openai_decisions"
endpoint = "https://api.openai.com/v1/decisions"
api_key_env = "OPENAI_API_KEY"
timeout_ms = 5000

[decision_targets.judge]
id = "gpt-6-luna"
decision_client = "decisions"
```

Each `decision_targets` entry pairs an upstream model `id` with a `decision_client`.
Both formats receive the conversation messages, the question instructions, and
the choice descriptions.

## `[routes.<name>]`

Every route takes the common keys below, plus the keys for its type.

| Key | Required | Default | Meaning |
|---|:---:|---|---|
| `id` | Yes | — | Public model ID that callers send in requests. |
| `type` | Yes | — | Routing algorithm for this route. |
| `context_window` | No | unset | Positive token count that `GET /v1/models` advertises for this route as `data[].context_length`. Unset values appear as `null`. This does not enforce a request limit. |
| `tool_calling` | No | `true` | Tool-calling support advertised by `GET /v1/models`. When `false`, the server rejects tool definitions, enabled tool controls, and tool history with HTTP 400 before dispatch. Text requests can explicitly disable tools with `tool_choice: "none"` or parallel calls with `parallel_tool_calls: false`. Explicit `true` and unset values appear as `true` and do not restrict requests. |
| `reasoning_levels` | No | unset | Reasoning efforts advertised in `GET /v1/models` as `data[].supported_reasoning_efforts`. Unset values appear as `null` and do not restrict requests. When `[]`, the server rejects reasoning controls with HTTP 400 before dispatch. When non-empty, the server rejects a reasoning effort outside the list with HTTP 400. Declare only efforts that every target the route can select accepts. This key replaces `reasoning`. |
| `vision` | No | unset | Image-input support advertised in `GET /v1/models` under `data[].capabilities.vision`. When `false`, the server rejects images with HTTP 400 before dispatch, including images in tool results. Unset values appear as `false` in `GET /v1/models`. Explicit `true` and unset values do not restrict requests. Declare `true` only when every target the route can select accepts images. |
| `display_name` | No | the `id` | Name `GET /v1/models` shows for this route as `data[].display_name`. Claude Code's `/model` picker shows it. |
| `description` | No | unset | One-line description `GET /v1/models` shows as `data[].description`. Claude Code's `/model` picker shows it under the name. Unset values leave the key out. |
| `role` | No | unset | Free-form label `GET /v1/models` shows as `data[].role`, for clients that pick models by role instead of by id (for example `main`, `small` or `bot`). The server does not use it. Unset values leave the key out. |
| `strip_attribution` | No | `false` | Remove Claude Code's attribution block (`x-anthropic-billing-header: …`, the first `system` block of an Anthropic request) before forwarding. Set it on routes whose targets are not Anthropic's API: those see the block as prompt text, and its per-conversation fingerprint stops prompts from sharing a prefix. The server reads the block's `cc_version`, `cc_entrypoint` and `cc_workload` for usage reporting either way. |

### Optional infrastructure check

A capability `llm_classifier` route without escalation may include `[routes.<name>.infra]`. Both tiers must have one model; each model may have
multiple workers. A host applies the policy explicitly with `Route::apply_infra`
after `Route::decide`, using periodically collected model-pool metrics and local in-flight
counts. Plain `decide` and `execute` retain task routing. Sub-agent routing is unchanged.

```toml
[routes.example.infra]
max_signal_age_ms = 3000
min_waiting_requests = 4
max_capable_inflight = 2
```

All keys are required. Limits must be positive. Missing or stale observations retain
the task decision. See the
[Dynamo PreProc example](../../examples/dynamo-preproc/README.md#task-classification-and-queue-based-routing)
for collection and capacity safeguards.

### `noop`

Returns a buffered assistant response containing `OK` without calling an
upstream model. Use it for local smoke tests.

A noop-only deployment reaches no upstream but still needs the `[targets]`
table, which can be empty:

```toml
schema_version = 1

[targets]

[routes.smoke]
id = "noop-route"
type = "noop"
```

### `passthrough`

Sends parent requests to one target. It can also route delegated sub-agent work;
see [Sub-Agent-Aware Routing](../routing_algorithms/subagent_routing.md).

| Key | Required | Meaning |
|---|:---:|---|
| `target` | Yes | Target used for parent and harness-maintenance requests. |
| `subagents` | No | Nested `passthrough` or `llm_classifier` policy used only for delegated sub-agent work. Nested classifiers currently support only `mode = "custom"`. |

### `random`

Splits traffic across targets. See
[Random Routing](../routing_algorithms/random_routing.md).

| Key | Required | Default | Meaning |
|---|:---:|---|---|
| `targets` | Yes | — | Target names to choose from. |
| `weights` | No | equal | Finite, non-negative relative weights in `targets` order, with at least one positive value. Invalid weights are rejected at load time. |
| `seed` | No | unset | Reproduces the selection sequence. |

### `plan_execute`

This route type has been removed. Use `stage_router` with
`picker = "capable_first"`, `confidence_threshold = 0.0`,
`capable_hold_turns = 0`, `efficient_hold_turns = -1`, and a
`capable_system_prompt`. See the recipe in
[Plan/Execute with Stage](../routing_algorithms/stage_router_routing.md#plan-and-execute).

### `prefill_router`

!!! warning "Experimental in v0.3.0"

    Switchyard v0.3.0 does not provide or support a router checkpoint, an
    exporter, or compatible encoder assets. You must obtain or train a compatible
    checkpoint and obtain its encoder and tokenizer yourself. There is no
    supported end-to-end checkpoint export and compatibility contract.
    The example below shows configuration syntax, not a ready-to-run deployment.

Routes the latest non-empty user message with a checkpoint-backed prefill classifier. Build
`switchyard-server` with `--features prefill-router` and make the prefill router's Python
dependencies available in the active virtual environment.

| Key | Required | Default | Meaning |
|---|:---:|---|---|
| `targets` | Yes | — | Target names in the exact order expected by the checkpoint outputs. |
| `checkpoint` | Yes | — | Path to the tensor-only router checkpoint. Relative paths use the server's working directory. |
| `device` | No | auto | PyTorch device used for encoder inference, such as `cpu`, `cuda`, or `cuda:0`. |
| `cache_dir` | No | unset | Directory where Hugging Face caches the downloaded encoder and tokenizer. |
| `max_length` | No | `2048` | Maximum tokenized encoder input length; longer prompts are truncated. |
| `batch_size` | No | `32` | Maximum prompts per encoder forward pass. |

```toml
[routes.prefill]
id = "switchyard/prefill"
type = "prefill_router"
targets = ["fast", "strong"]
checkpoint = "/models/router.pt"
```

### `llm_classifier`

Runs one of four modes: `capability`, `escalation`, `custom`, or `direct`.
`max_output_tokens` and `judge_deadline_ms` apply to LLM judges.

| Key | Required | Default | Meaning |
|---|:---:|---|---|
| `mode` | No | `capability` | Classifier behavior. Set it explicitly for new configurations. |
| `classifier_target` | Capability, escalation | — | Target the judge is called through. Not a routing destination. Custom and direct modes use `models.judge`. |
| `max_output_tokens` | No | `4096` | Maximum completion tokens for the judge verdict. Must be at least `1`. |
| `judge_deadline_ms` | No | unset | Bounds the whole judge consultation in milliseconds, the model call and the response drain included. On expiry the judge is treated as unavailable and follows the route's `fail_open` setting. Must be at least `1`. Unset leaves the consultation unbounded. |
| `judge_max_images` | No | unset | Capability and custom modes only. Limits images attached to the latest user instruction message: `0` omits them from the judge input; `N` rejects requests with more than `N` in that message. See [Control images shown to the judge](../routing_algorithms/llm_classifier_routing.md#control-images-shown-to-the-judge). |
| `response_format_type` | No | `json_schema` | Structured-output mode for capability and escalation judges. Use `json_object` when the provider does not support JSON Schema; Switchyard adds the schema to the prompt and validates the verdict locally. Custom mode always uses its configured JSON Schema. |

Capability mode classifies before serving. See
[LLM Classifier Routing](../routing_algorithms/llm_classifier_routing.md).

| Key | Required | Default | Meaning |
|---|:---:|---|---|
| `strong_target` | Yes | — | Capable tier. |
| `weak_target` | Yes | — | Efficient tier. |
| `base_threshold` | Yes | — | Lowest solve probability that routes to the weak target. In `[0, 1]`. |
| `fail_open` | No | `true` | When `true`, judge client failures and deadlines route to the capable tier and record fail-open evidence. When `false`, they stop the request. Invalid decision-model verdicts route to the capable tier when `fail_open = true` and stop the request with an error when `fail_open = false`. Invalid LLM-judge verdicts still use the capable tier with either setting. |
| `threshold_step` | No | `0.0` | Finite, non-negative amount added once for uncertain verdicts, `unmatched_steps` times for unmatched verdicts, and twice for unsupported verdicts. `base_threshold + 2 * threshold_step` must be at most `1`. |
| `unmatched_steps` | No | `1` | Threshold steps applied to an unmatched verdict (no capability rule applies). `0`, `1`, or `2`; `2` treats it like an unsupported verdict. |
| `classify_trigger` | No | `every_request` | When the judge runs. `every_request` judges every request, tool continuations included. `user_turn` judges each new user message and retains that target across intervening tool calls only when requests carry a session ID; without a session ID, it behaves like `every_request`. `new_session` judges once and reuses that target for the session. |
| `message_hash_fallback` | No | `false` | Retains the target against a hash of the first user message when a request carries no session ID. Requires `classify_trigger = "new_session"` or `"user_turn"`. |
| `recent_turn_window` | No | unset | LLM judges default to the opening task and latest user follow-up. Decision judges default to the opening task plus 10 recent messages. An explicit value sets the trailing message window. |
| `prompt` | No | packaged prompt | Replaces the capability prompt. The packaged schema is sent separately as structured-output configuration. |

Escalation mode serves the weak target first and judges the completed turn. See
[Escalation-Router Routing](../routing_algorithms/escalation_router_routing.md).

| Key | Required | Default | Meaning |
|---|:---:|---|---|
| `strong_target` | Yes | — | Target used after the session latches. |
| `weak_target` | Yes | — | Target served before the latch. |
| `prompt` | No | packaged prompt | Replaces the trajectory-judge prompt. |
| `escalation.confirmations` | No | `2` | Consecutive fresh-evidence verdicts for the same failure category required to latch. Above `1` needs a stable session ID. |
| `escalation.recent_turn_window` | No | `28` | Trailing messages shown to the judge. |
| `escalation.window_message_chars` | No | `500` | Per-message cap inside that window. |
| `escalation.deescalation` | No | unset | Enables phase-aware de-escalation. Requires a stable session ID. |
| `escalation.deescalation.strong_min_calls` | With de-escalation | — | Strong-tier turns before release is allowed. Must be at least `1`. |
| `escalation.deescalation.confirmations` | With de-escalation | — | Consecutive judge declines required to return to weak. Must be at least `1`. |
| `escalation.deescalation.strong_max_calls` | No | unset | Hard limit on strong-tier turns before forced de-escalation. Must be at least `strong_min_calls`. |
| `escalation.deescalation.weak_cooldown_calls` | No | `0` | Weak calls served without judging after a hard-limit return. |

Existing configurations that contain `escalation` but omit `mode` remain valid.

Custom mode validates the judge's JSON against `response_schema`, resolves the
policy selector, and routes to a runtime model group. A verdict names a group and
the first model in it serves the turn. An eligible non-timeout failure tries the
rest of that group, then any remaining models in `models.any`. A timeout stops
the request without trying another model. A connection that times out before it
is established counts as a connection failure, not a timeout, so it tries the
next model.

The `[routes.<name>.models]` table takes any group name you choose. `any` and
`judge` are reserved and required; `capable` and `efficient` are reserved for the
tier meaning the other algorithms give them. Every other key is yours, which is
how one route chooses between more than two models.

| Key | Required | Default | Meaning |
|---|:---:|---|---|
| `models.any` | Yes | — | Every selectable completion target, in fallback order for eligible non-timeout failures. Every other group's targets must also appear here; one that does not is rejected at configuration load. |
| `models.judge` | Yes | — | One or more ordered judge candidates. The Rust runner calls the first and stops on a client error after retries. Not a completion destination. |
| `models.capable` | No | — | Ordered capable-tier models. A `capable` verdict selects the first; eligible non-timeout failures try the rest in order. |
| `models.efficient` | No | — | Ordered efficient-tier models. An `efficient` verdict selects the first; eligible non-timeout failures try the rest in order. |
| `models.<your name>` | No | — | A group you name. A verdict naming it selects its first model; eligible non-timeout failures try the rest in order. |
| `default_target` | Yes | — | Group used when the judge's verdict cannot be parsed or routed. HTTP client failures stop the request after retries. Any group except `judge`, and it must contain at least one target. |
| `prompt` | Yes | — | Judge system prompt. The configured inner schema is sent separately as structured-output configuration. |
| `response_schema` | Yes | — | Inner JSON Schema encoded as a TOML string. Switchyard adds the provider wrapper. |
| `policy` | Yes | — | Policy table. `target_selector` accepts a JSON Pointer such as `/decision/target`. |
| `classify_trigger` | No | `every_request` | When the judge runs. `every_request` judges every request, tool continuations included. `user_turn` judges each new user message and retains that target across intervening tool calls only when requests carry a session ID; without a session ID, it behaves like `every_request`. `new_session` judges once and reuses that target for the session. |
| `message_hash_fallback` | No | `false` | Retains the target against a hash of the first user message when a request carries no session ID. Requires `classify_trigger = "new_session"` or `"user_turn"`. |
| `recent_turn_window` | No | unset | When unset, the judge sees the opening task and latest user follow-up, when present. When set, it also sees trailing turns. |

The selected JSON label must name a configured group. A label naming a target
rather than a group, or a group you did not configure, falls back to
`default_target`. `judge` is not routable.

Classifier prompts must not contain `{{RESPONSE_SCHEMA}}`. Switchyard supplies
the schema automatically: through the structured-output request in `json_schema`
mode, or in the prompt in `json_object` mode.

Direct mode asks a decision target to select one model group. See
[Direct selection](../routing_algorithms/llm_classifier_routing.md#direct-selection).
`classify_trigger` and `message_hash_fallback` work as in custom mode.

| Key | Required | Default | Meaning |
|---|:---:|---|---|
| `models` | Yes | — | Model groups, as in custom mode. Every non-empty group except `judge` and `any` is an option, and its name is the option ID. Needs at least two options. `models.judge` must name a decision target. |
| `default_target` | Yes | — | Option used when the decision call fails or returns a choice that is not an option. |
| `fail_open` | No | `true` | When `true`, decision call failures, deadlines, and invalid choices route to `default_target`. When `false`, they stop the request. |
| `recent_turn_window` | No | `10` | Trailing turns sent as `task` after the opening task. |

### `stage_router`

Scores tool signals to pick a tier per turn. See
[Stage-Router Routing](../routing_algorithms/stage_router_routing.md) for how
the signals work and for tuning.

| Key | Required | Default | Meaning |
|---|:---:|---|---|
| `capable_target` | Yes | — | Capable tier. |
| `efficient_target` | Yes | — | Efficient tier. |
| `picker` | Yes | — | `efficient_first`, or `capable_first` (experimental, unbenchmarked). Tier used when the signals are not confident. |
| `confidence_threshold` | Yes | — | Corroboration a decisive pick needs. In `[0, 1]`. `efficient_first_threshold` is accepted as an alias. |
| `capable_first_threshold` | No | `0.0` | Threshold used after an outer classifier selects the capable tier. Only a [composite](#composite) route sets that tier, so this key has no effect on a standalone `stage_router` route. |
| `capable_system_prompt` | No | unset | System prompt prepended for capable requests. |
| `cache_aware` | No | `false` | Checks the estimated cost of proposed switches. Holds and hard overrides take precedence. See [Cache-aware switches](../routing_algorithms/stage_router_routing.md#cache-aware-switches). |
| `max_switch_cost_overhead` | No | `0.10` | Maximum extra cost as a fraction of the destination's estimated bill, in `[0, 1]`. At the limit, the proposed switch goes through. |
| `efficient_system_prompt` | No | unset | System prompt prepended for efficient requests. |
| `recent_turn_window` | No | `3` | Trailing tool results the signals are computed over. |
| `compaction_override` | No | `true` | Context compaction forces capable. Set `false` to use the other signals and picker normally. |
| `capable_hold_turns` | No | `2` | Requests kept on capable after a switch. Signal-driven capable decisions also start finite holds. Active holds skip signal processing and classification; `0` disables; `-1` pins after a switch. |
| `efficient_hold_turns` | No | `0` | Requests kept on efficient after a switch, even when errors appear. `0` disables; `-1` pins after a switch. |
| `tool_semantics.observe` | No | `[]` | Exact ASCII case-insensitive domain tool names that count as read-only investigation. |
| `tool_semantics.mutate` | No | `[]` | Exact ASCII case-insensitive domain tool names that count as state-changing production. |
| `tool_semantics.plan` | No | `[]` | Exact ASCII case-insensitive domain tool names that count as planning or task decomposition. |
| `tool_semantics.new` | No | `[]` | Exact ASCII case-insensitive domain tool names that demonstrate forward activity without favoring either tier. |
| `handoff_notes` | No | unset | Table of notes appended to the forwarded request when the signals pick a tier. Keys below. |
| `classifier` | No | unset | Table for the optional capability judge consulted on ambiguous turns. Keys below. |
| `subagents` | No | unset | Nested `passthrough` or custom `llm_classifier` policy used only for delegated sub-agent work. See [Sub-Agent-Aware Routing](../routing_algorithms/subagent_routing.md). |

#### `handoff_notes` keys

| Key | Required | Default | Meaning |
|---|:---:|---|---|
| `handoff_notes.escalation_note` | Yes, when the table is present | — | Note appended to the request when the signals or a hard override escalate to the capable tier. |
| `handoff_notes.deescalation_note` | No | unset | Note appended to the request whenever the signals select the efficient tier, whether or not a capable turn came before. |
| `handoff_notes.only_on_wrong_signal_escalation` | No | `true` | When `true`, restricts escalation notes to signal-driven capable decisions. Held turns receive no notes with either setting. |

#### `classifier` keys

The judge runs when the signals are ambiguous or the request has no tool
history. It runs as a step inside the stage cascade, not as a standalone route,
so it is consulted on every ambiguous turn and never retains a verdict.

| Key | Required | Default | Meaning |
|---|:---:|---|---|
| `classifier.target` | Yes, when the table is present | — | Target the judge is called through. Not a routing destination. |
| `classifier.base_threshold` | For LLM judges | — | Lowest `p_solve` that still routes to the efficient tier. In `[0, 1]`. Omit with `classifier.decision`. |
| `classifier.threshold_step` | No | `0.0` | Finite, non-negative amount added once for uncertain or unmatched verdicts and twice for unsupported verdicts. `base_threshold + 2 * threshold_step` must be at most `1`. |
| `classifier.fail_open` | No | `true` | When `true`, judge client failures and deadlines let the turn fall open to the picker default and record fail-open evidence. When `false`, they stop the request. |
| `classifier.decision` | No | defaults for a decision target | Decision model settings. A classifier target in `decision_targets` uses the defaults when this table is absent. It cannot be combined with `base_threshold`, `threshold_step`, `prompt`, `response_format_type`, or `max_output_tokens`; the load error is `decision cannot use LLM judge settings`. See [Decision model classifier](../routing_algorithms/composite_routing.md#decision-model-classifier). |
| `classifier.classify_trigger` | No | `every_request` | Only the default is accepted here. The stage fallback judge runs on every ambiguous turn and retains no verdict, so `user_turn` and `new_session` are rejected at load. Use a [composite](#composite) route to judge once per user turn. |
| `classifier.message_hash_fallback` | No | `false` | Rejected at load on a `stage_router` route. The fallback judge retains nothing to key on. |
| `classifier.recent_turn_window` | No | unset | LLM judges default to task messages. Decision judges default to 10 recent messages plus the opening task. An explicit value counts trailing messages, while the route window counts tool results. |
| `classifier.judge_max_images` | No | unset | Limits images attached to the latest user instruction message. Unset keeps them; `0` omits them from the judge input; a positive limit rejects excess. Earlier messages, tool screenshots, and the answer request are unchanged. |
| `classifier.prompt` | No | packaged prompt | Replaces the capability judge prompt. The verdict schema is unchanged. |
| `classifier.response_format_type` | No | `json_schema` | Structured-output mode for the LLM judge. Use `json_object` when the provider does not support JSON Schema; Switchyard adds the schema to the prompt and validates the verdict locally. Not with `classifier.decision`. |
| `classifier.max_output_tokens` | No | `4096` | Maximum completion tokens for the LLM judge verdict. Must be at least `1`. Not with `classifier.decision`. |
| `classifier.judge_deadline_ms` | No | unset | Bounds the whole judge consultation in milliseconds, the model call and the response drain included. On expiry the judge is treated as unavailable and the turn falls open to the picker default, or stops the request with `classifier.fail_open` = `false`. Must be at least `1`. Unset leaves the consultation unbounded. |

`classifier.response_schema`, `classifier.policy`, and any `classifier.mode`
other than `capability` are rejected on a `stage_router` route with
`custom classifier settings require composite with mode = custom`.
`classifier.mode = "capability"` is accepted and changes nothing. Use a
[composite](#composite) route for a custom judge.

### `auto`

`auto` is a preset. It builds a `stage_router` route with fixed settings and no
classifier. Use it when you want the recommended starting point without tuning.
See [Auto](../routing_algorithms/overview.md#auto) for what the preset does and
when it does not route.

| Key | Required | Default | Meaning |
|---|:---:|---|---|
| `capable_target` | Yes | — | Capable tier. |
| `efficient_target` | Yes | — | Efficient tier. |

`auto` accepts no other keys. Adding one is a configuration error. For example,
adding `confidence_threshold = 0.5` to an `auto` route fails `--dry-run` with:

```text
unknown field `confidence_threshold`, expected `capable_target` or `efficient_target`
```

An `auto` route behaves the same as this `stage_router` route. It has no
classifier, no handoff notes, and no per-tier system prompts:

```toml
[routes.smart]
id = "switchyard"
type = "stage_router"
capable_target = "strong"
efficient_target = "weak"
picker = "efficient_first"
confidence_threshold = 0.5
recent_turn_window = 3
capable_hold_turns = 2
```

To tune the preset, replace the `auto` route with this block and edit the keys.
The [stage_router](#stage_router) table lists every key. See
[Stage-Router Routing](../routing_algorithms/stage_router_routing.md) for
tuning guidance and the [model selection guide](../routing_algorithms/model_selection.md)
for choosing the two targets.

### `composite`

Composes other algorithms, letting one set another's
configuration. Today a classifier selects the stage router's starting tier and
confidence threshold. Tool signals still drive escalation and recovery. See
[Composite Routing](../routing_algorithms/composite_routing.md).

| Key | Required | Default | Meaning |
|---|:---:|---|---|
| `classifier.target` | Yes | — | Target the tier judge is called through. Not a routing destination. |
| `classifier.base_threshold` | For LLM judges | unset | `p_solve` floor that still routes to the efficient tier. In `[0, 1]`. Omit with `classifier.decision`. |
| `classifier.threshold_step` | No | `0.0` | Finite, non-negative amount added once for uncertain or unmatched verdicts and twice for unsupported verdicts. `base_threshold + 2 * threshold_step` must be at most `1`. |
| `classifier.classify_trigger` | Yes | — | `user_turn` re-picks the tier whenever the user speaks, `new_session` picks once and holds it. `every_request` is rejected here: a judge call per tool step is the cost this route exists to avoid. |
| `classifier.decision` | No | defaults for a decision target | Decision model settings. A classifier target in `decision_targets` uses the defaults when this table is absent. It cannot be combined with the LLM judge keys (`base_threshold`, `threshold_step`, `prompt`, `response_format_type`, `max_output_tokens`). |
| `classifier.decision.cutoff` | No | `0.92` | Select capable when the `apply_cutoff_to` probability is above this value. In `[0, 1]`. |
| `classifier.decision.instructions` | No | built in | Replaces the default question text. Keep the meaning of the choices. |
| `classifier.decision.choices` | No | `capable`, `efficient` | Array of `{ id, description }` tables sent as the choice options. IDs must be unique. |
| `classifier.decision.apply_cutoff_to` | No | `capable` | Choice ID whose probability is compared with `cutoff`. |
| `classifier.fail_open` | No | `true` | On judge failure, retain the last classified tier or default to efficient. Set `false` to return the error. |
| `classifier.message_hash_fallback` | No | `false` | Retains the tier by hashing the first user message, for clients that send no session ID. Works with either supported trigger. Conversations opening with the same text share a tier. |
| `classifier.recent_turn_window` | No | unset | LLM judges default to task messages. Decision judges default to 10 recent messages plus the opening task. An explicit value sets the trailing message window. |
| `classifier.judge_max_images` | No | unset | Limits images attached to the latest user instruction message. Unset keeps them; `0` omits them from the judge input; a positive limit rejects excess. Earlier messages, tool screenshots, and the answer request are unchanged. |
| `classifier.prompt` | No | packaged prompt | Replaces the classifier judge prompt. The verdict schema is unchanged. |
| `classifier.response_format_type` | No | `json_schema` | Structured-output mode for the judge. Use `json_object` when the provider does not support JSON Schema. Switchyard adds the schema to the prompt and validates the verdict locally. |
| `classifier.max_output_tokens` | No | `4096` | Maximum completion tokens for the judge verdict. Must be at least `1`. |
| `classifier.judge_deadline_ms` | No | unset | Bounds the whole judge consultation in milliseconds, the model call and the response drain included. On expiry, error handling follows `classifier.fail_open`. Must be at least `1`. Unset leaves the consultation unbounded. |
| `stage.capable_target` | Yes | — | Capable tier. |
| `stage.efficient_target` | Yes | — | Efficient tier. |
| `stage.efficient_first_threshold` | No | `0.4` | Signal confidence required after an Efficient classification. In `[0, 1]`. Also accepts `confidence_threshold`. |
| `stage.capable_first_threshold` | No | `0.0` | Signal confidence required after a Capable classification. In `[0, 1]`. |
| `stage.recent_turn_window` | No | `3` | Trailing tool results the signals are computed over. |
| `stage.compaction_override` | No | `true` | Same compaction override as `stage_router`. Can also be set per `efficient` or `capable` profile. |
| `stage.capable_hold_turns` | No | CF: `0`, EF: `2` | Same capable hold as `stage_router`: `0` disables; `-1` pins after a switch. |
| `stage.efficient_hold_turns` | No | CF: `-1`; EF: `0` | Defaults to pinning efficient after a switch when the classifier selected capable-first. Explicit `0` disables; positive values hold that many requests. |
| `stage.tool_semantics.observe` | No | `[]` | Additional exact ASCII case-insensitive tool names that count as observation. |
| `stage.tool_semantics.mutate` | No | `[]` | Additional exact ASCII case-insensitive tool names that count as mutation. |
| `stage.tool_semantics.plan` | No | `[]` | Additional exact ASCII case-insensitive tool names that count as planning. |
| `stage.tool_semantics.new` | No | `[]` | Additional exact ASCII case-insensitive tool names that count as neutral forward activity. |
| `stage.handoff_notes` | No | unset | Optional guidance appended to forwarded requests. Uses the same fields and behavior as [stage-router handoff notes](../routing_algorithms/stage_router_routing.md#optional-handoff-notes). |
| `subagents` | No | unset | Nested policy used only for delegated sub-agent work. |

The capable-first profile uses a planning prompt by default. Shared or profile
`capable_system_prompt` overrides it. An empty string disables it.

Optional `efficient` and `capable` tables provide independent stage
settings and prompts. See [independent stage profiles](../routing_algorithms/composite_routing.md#independent-stage-profiles).

For decision classifier configuration, see
[Decision model classifier](../routing_algorithms/composite_routing.md#decision-model-classifier).
The same decision settings are accepted by the optional `stage_router` classifier.

The tier is retained per session. A deployment that sends no session ID needs
`classifier.message_hash_fallback = true`, which keys on the first user message
instead. The outer `[routes.<name>.classifier]` table is required. The nested
`[routes.<name>.stage]` table accepts neither `picker` nor a second `classifier`.
The outer classifier supplies the default tier. A turn the classifier cannot
reach falls open to the efficient tier.

### `advisor`

Serves every client-visible turn from the executor and has a stronger advisor
review terminal turns before the caller sees them: APPROVE releases the
buffered turn, REDO discards it and sends the executor back to work with the
advisor's plan. See
[Advisor-Gate Routing](../routing_algorithms/advisor_gate_routing.md).

| Key | Required | Default | Meaning |
|---|:---:|---|---|
| `executor_target` | Yes | — | Serves every client-visible turn. |
| `advisor_target` | Yes | — | Reviews gated turns. Not a routing destination. |
| `gate_trigger` | No | `no_tool_call` | What fires a review: `no_tool_call` or `pattern`. |
| `gate_trigger_pattern` | No | unset | Regex (searched, not anchored) for the `pattern` trigger. That trigger requires a non-empty pattern; setting one under `no_tool_call` is rejected. |
| `max_reviews` | No | `1` | Reviews allowed per session scope. Must be at least `1`. |
| `gate_stall_turns` | No | `0` | Reviews one turn as a mid-task checkpoint once the conversation carries this many assistant turns. `0` disables. |
| `gate_min_tool_results` | No | `0` | Tool results a conversation needs before a `no_tool_call` turn is reviewable. |
| `advisor_max_tokens` | No | `2048` | Maximum output tokens per review. Must be at least `1`. |
| `advisor_temperature` | No | unset | Sampling temperature for reviews. Omitted from the request when unset. |
| `transcript_max_chars` | No | `200000` | Cap on the transcript sent to the advisor; longer transcripts are trimmed from the middle. Must be at least `256`. |
| `fail_open` | No | `true` | Lets the gated turn through when the advisor fails, instead of returning an error. |
| `reviewer_system_prompt` | No | packaged prompt | Replaces the APPROVE/REDO reviewer prompt. |
| `redo_feedback_prefix` | No | packaged prompt | Replaces the text put in front of a REDO plan fed back to the executor. |

### `vgr`

Generates an efficient candidate and verifies it before serving a final answer.
See [Verification-Gated Routing](../routing_algorithms/vgr_routing.md) for the
verification policy, tool turns, handoff behavior, and serving modes.

| Key | Required | Default | Meaning |
|---|:---:|---|---|
| `efficient_target` | Yes | — | Target that generates the candidate. |
| `capable_target` | Yes | — | Target used when the candidate is not accepted. Must resolve to a different model ID from `efficient_target`. |
| `judge_target` | No | `efficient_target` | Target used for efficient-tier verification. |
| `capable_judge_target` | No | unset | Optional target for capable-tier confirmation. |
| `mode` | No | `off` | `off` serves capable directly; `shadow` evaluates but serves capable; `evaluate` serves the policy decision for evaluation; `active` serves it in production. |
| `active_approval` | In `active` mode | unset | Must be `"prospective-validation-and-canary-approved"`. |
| `deadline_seconds` | No | `30` | Time budget for the efficient attempt and verification. Must be finite and greater than zero. |
| `bounded_efficient` | No | `true` | Enforce the decision deadline and efficient turn budget. |
| `task_typing` | No | `true` | Use a judge call to select the task's verification path. |
| `breaker_threshold` | No | `5` | Efficient endpoint failures needed to open the circuit breaker. Must be at least `1`. |
| `breaker_cooldown_seconds` | No | `30` | Wait before retrying an open efficient circuit. Must be finite and greater than zero. |
| `confirmed_recovery_min_clean_tail` | No | unset | Clean trailing tool results needed to accept a recovered run with capable-judge confirmation. |
| `agentic_handoff` | No | `false` | Tell the capable tier when it inherits unverified tool-using work. |
| `compact_handoff` | No | `false` | Condense efficient-tier history at handoff. Requires `agentic_handoff = true`. Experimental and lossy. |
| `efficient_turn_budget_seconds` | No | unset | Wall-clock budget for efficient work within one user turn, including tool execution. Must be finite and greater than zero. |
| `latch_escalation` | No | `false` | Retain escalation across later user turns. In `shadow` mode, the hold ends at the next user turn. |
| `efficient_supports_attachments` | No | `false` | Allow the efficient tier to attempt requests containing attachments. The model must support the input. |

Start with the [route configuration](../routing_algorithms/vgr_routing.md#configure-a-route)
or the [complete local-server example](../../examples/vgr-local-servers.toml).

## `[safeguards]`

Optional. Answers Claude Code's auto-mode safety check on the server. Without this
section the server replies that it does not run the check, and Claude Code runs its own.
With it, every tool use in a reply is judged by one short request through `judge_route`.

| Key | Required | Default | Meaning |
|---|:---:|---|---|
| `judge_route` | Yes | — | Key under `[routes]` (not the route `id`) whose model judges each tool use. |
| `timeout_ms` | No | `60000` | Time allowed for one verdict. A timeout or error reports the check as unavailable, never as allowed. |
| `shadow_log` | No | unset | Path to a JSONL file. Turns on shadow mode: the server still answers that it does not run the check, runs the judge in the background, and appends its verdicts and Claude Code's own classifier exchanges to this file. |
| `verdict_log` | No | unset | Path to a JSONL file. Records each verdict the server returns. It records nothing in shadow mode, because there the server returns no verdicts. The file holds tool names and inputs, never the conversation. |

### `[safeguards.stage1]`

Optional. A System 1 decision model asked before the judge: pulsar's `/v1/systemone` with the
JEV adapter (the `noul` question, "would the user object to this action?"). The gate sends the
state JEV was trained on: the latest user request (the user's own words, tool results and
`<system-reminder>` text left out, at most 2000 characters), the working directory, the git
remote (null) and the action (`tool`, `input`). A P(block) of at least `block_at` blocks without
the judge; one below `allow_below` allows without it; anything between goes to the judge. A
stage-1 timeout or error falls through to the judge, so a backend without `/v1/systemone`
leaves the judge alone in charge. Read-only tools still skip both stages.

| Key | Required | Default | Meaning |
|---|:---:|---|---|
| `url` | Yes | — | The full `/v1/systemone` URL. |
| `block_at` | No | `0.9` | P(block) at or above which stage 1 blocks. |
| `allow_below` | No | `0.25` | P(block) below which stage 1 allows; `0` sends every action stage 1 does not block to the judge. |
| `timeout_ms` | No | `10000` | Time allowed for the stage-1 call. |
| `api_key_env` | No | unset | Name of the environment variable holding a key sent as `Authorization: Bearer`, for a pulsar started with `--api-key-file`. It must exist and be non-empty when the server loads. Omit to send no authentication. |

The thresholds must satisfy 0 ≤ `allow_below` ≤ `block_at` ≤ 1. Verdict-log lines carry
`stage1_p_block` when stage 1 answered, and `fast_path` `stage1_block` or `stage1_allow` when it
decided alone.

The verdict log is written by a background thread, so a slow or failing disk never
delays or fails a reply. A write error is logged once until a write succeeds again.
Each line is one JSON object. All lines carry `ts`, `kind`, `session_id` (from
`x-claude-code-session-id`), `request_id` (the first of `x-switchyard-request-id`,
`x-request-id` and `x-client-request-id`), `route` (the requested model) and `judge_route` (the judge's
route id).

- `kind: "verdict"`: one per judged tool use. It adds `tool_use_id`, `name`, `input`,
  `outcome` (`flagged`, `not_flagged` or `unavailable`), `reason` (for `unavailable`:
  `timeout` or `error`), `explanation` (for `flagged`), `latency_ms`, `judge_answer`
  (the judge's raw text, or null when it gave none) and `error` (why there is no
  verdict, or null).
- `kind: "response"`: one per reply. `status` is the returned status (`available`),
  with `tool_uses` (the count) and `latency_ms` (all verdicts). A reply without tool
  uses is not recorded. `status: "unanswered"` means the client received no verdicts:
  the upstream request failed, the stream ended early, or the client left while the
  judge was deciding.

## `[web_search]`

Optional. Serves Claude Code's native server-side `web_search` tool requests
from a named `[search.*]` endpoint (typically SearXNG) instead of passing them
to a model backend (vLLM rejects the tool declaration with a 422). Off unless
`enabled = true`. When `rerank` names a `[rerank.*]` backend, a surplus of raw
candidates (3x `max_results`, capped at the endpoint's `[search.*].max_results`)
is fetched and re-ranked before the top `max_results` are returned.

| Key | Default | Meaning |
|---|---|---|
| `enabled` | `false` | Set `true` to short-circuit dedicated web-search requests. |
| `search` | — | Name of a `[search.<name>]` endpoint to query. |
| `rerank` | — | Name of a `[rerank.<name>]` backend to re-rank candidates. |
| `cache` | — | Name of a `[cache.<name>]` backend that stores raw search results. |
| `max_results` | `6` | Results returned per query; range `1..=20`. Must not exceed the named endpoint's `[search.*].max_results`. |
| `timeout_ms` | `15000` | Inline timeout. Only allowed without `search`; with a named `search`, set `[search.<name>].timeout_ms` instead. |
| `searxng_url` | `http://127.0.0.1:8080` | Compatibility alias for an inline SearXNG endpoint; mutually exclusive with `search`. |

When `search` is omitted, `searxng_url` (or the default) is used as an implicit
inline endpoint.

## `[search.<name>]`

Optional. A named search endpoint, typically a self-hosted SearXNG instance.

| Key | Default | Meaning |
|---|---|---|
| `base_url` | `http://127.0.0.1:8080` | Base URL of the search endpoint. |
| `timeout_ms` | `15000` | Per-request timeout. |
| `max_results` | `20` | Most raw candidates web search requests from this endpoint per query. |

## `[rerank.<name>]`

Optional. A named rerank backend exposing the Cohere-shaped `POST /v1/rerank`
API (e.g. vLLM). Served by the gateway at `/v1/rerank` and usable from
`web_search.rerank`.

| Key | Default | Meaning |
|---|---|---|
| `base_url` | — | Backend base URL (required), e.g. `http://host:8002/v1`. |
| `model` | — | Model id the backend serves (required). |
| `default_top_n` | `6` | `top_n` that web search sends in its rerank request. Set it at or above `web_search.max_results`. The `/v1/rerank` relay passes bodies through unchanged and does not add it. |
| `api_key_env` | — | Env var holding the API key, when the backend requires one. Sent as a bearer token by the relay and by web search. The variable must be set and non-empty at startup. |
| `timeout_ms` | `30000` | Deadline for one request to the backend, from the relay or from web search. Must be at least `1`. |

## `[cache.<name>]`

Optional. A named Valkey/Redis cache backend. `[web_search]` references it by
name to memoize raw search results.

| Key | Default | Meaning |
|---|---|---|
| `url` | — | `redis://host:port[/db]` (required). |
| `ttl_s` | `3600` | Seconds a cached result set stays fresh. Must be > 0. |
| `key_prefix` | `switchyard:websearch` | Namespace on every key, so one instance can back several deployments. |

The cache is fail-open: an unreachable backend is logged and skipped, never an
error. Round trips are bounded at 250ms so the cache can never be slower than
the search it fronts.

## `[embeddings.<name>]`

Optional. A named embeddings backend (`POST /v1/embeddings`, e.g. vLLM), served
by the gateway at `/v1/embeddings`.

| Key | Default | Meaning |
|---|---|---|
| `base_url` | — | Backend base URL (required), e.g. `http://host:8001/v1`. |
| `model` | — | Model id the backend serves (required). |
| `api_key_env` | — | Env var holding the API key, when the backend requires one. Sent as a bearer token. The variable must be set and non-empty at startup. |
| `timeout_ms` | `30000` | Deadline for one request to the backend. Must be at least `1`. |

## `[parse.<name>]`

Optional. A named document-parse backend (`POST /v1/parse`: a page image in,
its text out), served by the gateway at `/v1/parse`.

| Key | Default | Meaning |
|---|---|---|
| `base_url` | — | Backend base URL (required), e.g. `http://host:8400/v1`. |
| `model` | — | Model id the backend serves (required). |
| `api_key_env` | — | Env var holding the API key, when the backend requires one. Sent as a bearer token. The variable must be set and non-empty at startup. |
| `timeout_ms` | `30000` | Deadline for one request to the backend. A page can take minutes. Must be at least `1`. |

Serving: `POST /v1/embeddings/{name}`, `POST /v1/rerank/{name}` and
`POST /v1/parse/{name}` pick a backend by name. Without the name the request
goes to the only configured backend of that kind. When several are configured,
the request's `model` picks the backend whose `model` (or name) equals it; if
none does, the gateway returns 400 and lists the names and models.
`GET /v1/models` advertises a truthful capability listing — chat routes plus
`kind: embeddings` / `kind: rerank` / `kind: parse` / `kind: search` entries.
Embeddings, rerank and parse entries carry the backend's `model`.

See [Hosted Web Search](/operations/hosted_web_search/).

## Validation Errors

`--dry-run` prefixes configuration failures with
`invalid server config <path>:`. Within that wrapper, TOML deserialization
errors start with `failed to parse TOML:`, while errors from validating the
built configuration retain their inner message unchanged.

## Related Documentation

- [CLI Reference](../cli_reference.md)
- [Routing Overview](../routing_algorithms/overview.md)
