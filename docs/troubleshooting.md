# Troubleshooting

[← Back to README](../README.md)

## LM Studio model stuck after an error

Llama 3 8B in LM Studio sometimes ends up in a broken state: a corrupted KV cache
(`inconsistent sequence positions` in the server log) or a lost GPU device
(`vk::Queue::submit: ErrorDeviceLost`). The server keeps running and lists the model as
loaded, but every chat request returns HTTP 400 until the model is reloaded.

- **Detection.** On a 400, the client sends a one-token "ping". If even that is rejected,
  the model is broken, not the request. The UI then shows an error box asking you to
  reload the model, and the API returns 503 with `"status": "model_error"`. A 400 that
  the ping passes, such as a prompt over the context length, is reported as an ordinary
  request error.
- **Fix by hand.** Unload and load the model in LM Studio, or run:

  ```
  lms unload meta-llama-3-8b-instruct
  lms load meta-llama-3-8b-instruct
  ```
- **Automatic recovery.** With `LLM_AUTO_RELOAD=true`, the client runs those two commands
  itself and retries the question once. In testing, recovery took about a minute.
  It needs LM Studio's `lms` CLI (on `PATH` or in `~/.lmstudio/bin`) and an
  `LLM_BASE_URL` on `localhost`. Inside Docker, the CLI isn't available, so reload by hand.
- **Long eval runs** (`--with-citations`, `--with-correctness`, `--with-generation`) stop
  after 3 consecutive LLM failures, rather than failing every remaining question. The
  questions answered so far are still saved, and the run exits with an error that says
  the results are partial. Reload the model and run the same command with `--resume` to
  continue: saved answers are reused, and only missing or failed questions are asked again.

## Integrated GPUs crash more often

On a laptop with Intel Iris Xe graphics, the device-lost error hit after a few to a
dozen answers with the full model on the GPU. A reload helped only until the next long
prompt.

- Keep the default `LLM_TIMEOUT` (300 s) or raise it. Requests are never resent
  automatically: LM Studio keeps generating an answer the client gave up on, so a resent
  request runs alongside it and adds load. That overlap preceded the crashes when the
  timeout was 120 s.
- Loading the model with `--gpu off` avoids the GPU for generation, but on that laptop it
  made each answer take about 6 minutes instead of 1–3.
