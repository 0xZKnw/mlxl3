# Telegram release announcements

The `Telegram release announcement` workflow posts published GitHub releases
(Desktop and engine, stable and prereleases) to the public channel
[t.me/mlxl3](https://t.me/mlxl3) through a Telegram bot. Drafts are rejected.

## Setup

1. In Telegram, open [@BotFather](https://t.me/BotFather), send `/newbot`, pick
   a name and a username ending in `bot`, and copy the token it returns.
2. In the `mlxl3` channel: Manage channel → Administrators → Add admin, pick the
   bot, and leave only **Post messages** enabled.
3. Store the token as the Actions secret `TELEGRAM_BOT_TOKEN`
   (`gh secret set TELEGRAM_BOT_TOKEN --repo 0xZKnw/trellis`, which prompts for
   the value without echoing it). Never commit, print or share the token.
4. Optional: the Actions variable `TELEGRAM_CHAT_ID` overrides the target chat
   (`@username` or a `-100…` numeric channel id). It defaults to `@mlxl3`.
5. Check the workflow run after each release. To announce an existing published
   release, manually run the workflow with its exact tag in the `tag` input.

The workflow checks out the default branch, accepts only this repository's
published release URLs, and calls `getChat` before posting to make sure the
target is the configured channel. Posts stay short so the channel's own
messages are not buried: release kind and title, the first prose line of the
notes (at most 200 characters) and a "Release notes" link, with the link
preview disabled. Every release field is HTML-escaped. Telegram
has no deduplication: a manual rerun posts again, so check the channel first.
If a run fails or configuration is missing, the release is still published but
the Telegram announcement is not confirmed.
