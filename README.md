# hermes-kiro-provider

Native Kiro model-provider plugin for Hermes. It connects directly to Kiro over HTTPS—no local proxy, daemon, helper binary, or `kiro-cli`.

## Native Hermes integration

- **Authentication:** `hermes auth add|status|refresh|logout kiro`
- **Credential storage:** OAuth tokens and Kiro metadata live in Hermes' profile-scoped `auth.json` credential pool, including multi-account priority and safe cross-process refresh
- **Usage:** the normal `/usage` command renders Kiro allowances and reset times
- **Models:** live Kiro models appear in main and auxiliary model pickers, with curated offline fallbacks
- **Capabilities:** Hermes knows which bundled fallback models support tools; Claude and GPT models also declare vision, while DeepSeek, MiniMax, GLM and Qwen stay text-only
- **Transport:** direct Kiro event streams, tool calls/results, and automatic 401 recovery

```mermaid
flowchart LR
    U[User] --> A[hermes auth ... kiro]
    A --> S[$HERMES_HOME/auth.json]
    H[Hermes CLI / Gateway] --> P[kiro-provider]
    P --> S
    P --> T[Shared HTTPS pool]
    T --> K[Kiro APIs\nstream · models · usage]
```

## Install

Use Hermes' built-in plugin installer (Hermes Agent 0.23.1 or newer):

```bash
hermes plugins install kiro-provider
```

Plugins are profile-scoped. Install once per profile that should use Kiro:

```bash
hermes --profile work plugins install kiro-provider
```

Restart an already-running multiplexed gateway once after installation so it imports the provider:

```bash
hermes gateway restart
```

For a non-multiplexed gateway serving one named profile:

```bash
hermes --profile work gateway restart
```

## Authenticate

```bash
hermes auth add kiro
```

Choose AWS Builder ID, corporate IAM Identity Center, Google or GitHub interactively. Google and GitHub show a URL and a code to enter in the browser; the plugin stores and refreshes the tokens in the Hermes credential pool. They use Kiro's undocumented desktop auth endpoints and always sign in to `us-east-1`. Provider-specific auth values are requested by the plugin because `hermes auth` intentionally does not add plugin-defined flags.

For IAM Identity Center, a single Kiro profile is selected automatically. If several are available, choose a number in the terminal after device authorization. There is no default. To skip the profile prompt (required without a terminal when several profiles exist), supply an ARN returned for your account:

```bash
KIRO_PROFILE_ARN='arn:aws:codewhisperer:eu-central-1:123456789012:profile/team' hermes auth add kiro
```

The standalone `provider/commands.py login` accepts `--profile-arn <ARN>` instead. The plugin saves credentials only after validating the selection. Later requests use the saved profile, not the environment variable.

**Importing a kiro-cli login.** Menu entry 5 does not run a browser flow; it reuses the sign-in of [Kiro CLI](https://kiro.dev/docs/cli/). Run `kiro-cli login`, choose Google or GitHub, then run `hermes auth add kiro` and pick option 5. The plugin reads `kirocli:social:token` from kiro-cli's local database (read-only), proves it with one refresh, and keeps its own copy of the refresh token in Hermes' credential pool. Kiro has not rotated this refresh token in testing, so the plugin and kiro-cli can each refresh independently; if kiro-cli is signed out or you log in again, repeat the two commands.

Useful native commands:

```bash
hermes auth status kiro
hermes auth list kiro
hermes auth refresh kiro
hermes auth logout kiro
```

For a named profile, use Hermes' global profile option:

```bash
hermes --profile work auth add kiro
```

Then select Kiro for the main model or any auxiliary task through the normal Hermes model pickers. When Kiro is active, `/usage` uses the provider's native account-usage hook.

## Prompt caching

The plugin derives a stable Kiro `conversationId` from the Hermes cache scope or session. Calls without either get a fresh ID. For eligible models it marks long prefixes with `cachePoint`, estimating size at three characters per token. If Kiro specifically rejects the markers, the plugin retries once without them.

Kiro decides whether to reuse a prefix. In our [three-turn comparison](https://github.com/anpicasso/hermes-kiro-provider/pull/18#issuecomment-7823234507), the stable ID reduced GPT-5.6 Terra credit use; markers alone did not. Claude Sonnet 5.5 already charged less for follow-ups. When Kiro omits `tokenUsage`, zero cached tokens in Hermes does not mean the request was billed at full price. The plugin never estimates cache hits from credits.

## Development

```bash
HERMES_HOME="$(mktemp -d)" \
PYTHONPATH="$HOME/.hermes/hermes-agent:provider" \
  "$HOME/.hermes/hermes-agent/venv/bin/python3" -m pytest tests -q

hermes plugins doctor ./provider --ci
```

## Data sent to Kiro

Kiro is an undocumented private API. The plugin identifies itself as the Kiro IDE in request headers and includes a machine ID hashed from the client ID or access token. Inference sends prompts, tool definitions and results, inline images and the conversation ID to Kiro. Use your own entitlement; never commit credentials.
