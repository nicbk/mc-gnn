# Running Modal From a Claude Code Cloud Session

How to make the `modal` command-line tool and Python client work inside a
Claude Code cloud session (claude.ai/code). It is easy to miss: without the
setup below, every Modal command fails with "Could not connect to the Modal
server" or hangs, and nothing points at the cause.

## Why it needs setup

- A cloud session sends all outbound traffic through an HTTPS proxy
  (`HTTPS_PROXY` is set in the session).
- Modal's client talks to its server over gRPC. The plain client does not
  route gRPC through an HTTP proxy, and an attempt to connect directly
  fails.
- Modal's optional extra `api-proxy-support` adds `python-socks` and
  `aiohttp-socks`. With them installed, the client reads the standard
  proxy variables (`HTTP_PROXY`, `HTTPS_PROXY`, `ALL_PROXY`, `NO_PROXY`)
  and tunnels its connection through the proxy. `MODAL_DISABLE_API_PROXY=1`
  turns this off. This is from the installed client's source,
  `modal/_utils/grpc_utils.py`, version 1.6.1.

## Setup, once per new container

1. Install the client with the extra, at the version pinned in `uv.lock`:

   ```bash
   uv pip install 'modal[api-proxy-support]==1.6.1'
   ```

   (Or `pip install` if the session is not using the project venv.)
2. Pass the credentials under the names Modal reads. The cloud environment
   stores them under different names, which Modal ignores:

   | Account | Environment has | Modal reads |
   |---|---|---|
   | The user's workspace | `MODAL_API_TOKEN_ID`, `MODAL_API_TOKEN_SECRET` | `MODAL_TOKEN_ID`, `MODAL_TOKEN_SECRET` |
   | The teammate's workspace (`koa-lanakila-chang`) | `MODAL_API_TOKEN_ID_2`, `MODAL_API_TOKEN_SECRET_2` | the same |

   Map them per command, so the account in use is always explicit:

   ```bash
   MODAL_TOKEN_ID="$MODAL_API_TOKEN_ID_2" MODAL_TOKEN_SECRET="$MODAL_API_TOKEN_SECRET_2" modal token info
   ```

## Checking it works (free)

`modal token info` prints the workspace the keys belong to. `modal app
list`, `modal volume list`, `modal secret list` and `modal billing summary`
are also read-only and start no compute.

## History

- 2026-10-13: first found while launching E5 stage 1. Recorded then only
  in [features/system2-graph/status.md](../../features/system2-graph/status.md)
  (the 2026-10-13 entries).
- 2026-10-17: a new session missed it, because the handoff did not repeat
  it, and wrongly concluded that Modal could not be reached from a cloud
  session. Moved here at the user's request.
