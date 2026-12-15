# The real goal: an assistant that works on other websites

`cinder/` trains a language model from scratch — the "weights". A browser assistant is a different
piece of software: something that reads a page and turns your request into text (and later, into
clicks). The starter for it is in `../Cinder Assistant/`. This file is how the two fit together.

## What the from-scratch model can and cannot do

| Assistant job | A 30M-param Cinder on TinyStories | What actually works today |
|---|---|---|
| Summarise a page you're reading | Echoes the page in tiny-children's-story style | Any hosted instruct model (or a 3B local model) |
| Answer questions about a page | Loses the thread after a paragraph or two | 8k+ context window |
| Reply sensibly to "how do I…" | Not trained on instructions at all | Instruction-tuned (SFT/DPO) model |
| Click through a site for you | Cannot plan, cannot emit tool calls | Agent loop (tool calling + function schema) |
| Run offline / private | ✅ (it's yours, small) | Small local models (Llama/Qwen 1B–3B via llama.cpp) |

**A pretrained-from-scratch 30M model taught on stories is not going to be your assistant.** What your
30 h/week is genuinely good for:

1. **You learn the whole stack** — tokenizer, transformer, data pipeline, training loop, eval, deployment.
   This is the part that most "assistant" projects skip and it's the part that transfers.
2. **A real product target that fits**: *summarise/explain this page*. There is a well-known research
   corpus for exactly that (`HuggingFaceFW/fineweb-edu` filtered summaries, or the `TL;DR` summaries in
   Reddit datasets). A 30–60M model fine-tuned to "page text → 2-sentence summary" is achievable and useful.
3. **An honest evidence trail**: loss curve, sample outputs, a writeup. That is a portfolio piece.

The assistant *logic* (reading the page, calling the model, showing replies) should ship on a model that
can actually follow instructions. Swap in Cinder later when it has earned its place.

## How the assistant is wired

`Cinder Assistant/` is a Manifest V3 Chrome extension:

- `manifest.json` — MV3, `side_panel` + `activeTab` + `scripting` + `storage`. `activeTab` is granted when
  you click the toolbar icon, so it can read the current tab without "read and change all your data on
  all websites" at install time.
- `background.js` — toolbar click opens the side panel (`chrome.sidePanel`).
- `panel.html` + `panel.js` — the chat UI. On send it runs a tiny injected function on the active tab to
  grab the visible text (6k chars), then POSTs `{messages:[...]}` to `ENDPOINT`.

```js
// panel.js
const ENDPOINT = "";   // empty -> offline stub that reports what it can see
//                   // local model:  "http://127.0.0.1:8080/v1/chat/completions"
//                   // hosted model: "https://your-worker.example.com/chat"
```

The request already uses the OpenAI-compatible `{messages, stream:false}` shape and reads
`choices[0].message.content`, so any OpenAI-compatible server or Worker works without changes.

### Local model (no key, no server cost)

```bash
# llama.cpp: download a small instruct GGUF (e.g. Qwen2.5-1.5B-Instruct-Q4_K_M.gguf), then:
./llama-server -m Qwen2.5-1.5B-Instruct-Q4_K_M.gguf -c 4096 --port 8080 --host 127.0.0.1
```
Set `ENDPOINT = "http://127.0.0.1:8080/v1/chat/completions"`. Unloaded model runs in ~1.5 GB of VRAM;
your RTX 5060 Laptop handles it easily. CORS: add `--api-key local` is not CORS; llama-server sends
`Access-Control-Allow-Origin: *` for local use, which is enough for the side panel's `fetch`.

### Hosted model (works from any browser install)

A Cloudflare Worker with a small `/chat` route that forwards to a model API with the key kept server-side
(the browser never sees it). Same request/response shape, so `panel.js` only changes `ENDPOINT`.

## Load it

1. `chrome://extensions` → enable **Developer mode** → **Load unpacked** → pick `Cinder Assistant/`.
2. Pin the icon, open any page, click it: the side panel opens.
3. Type a question before setting `ENDPOINT`: it replies with the page title and how much text it captured.
   That proves the page-reading half works, which is the part that only a browser extension can do.

Reload the extension from `chrome://extensions` after editing files.

## The path from here to "clicks things for you"

The next step after "read and explain" is an **agent loop**, and it needs a model that can emit tool calls:

1. **Tools as JSON functions**: `read_page()`, `click(selector)`, `type(selector, text)`, `scroll(dir)`,
   `open_url(url)`. Implement them in `panel.js` with `chrome.scripting.executeScript`.
2. **Loop**: send `{messages, tools}` → model returns a tool call → you execute it in the tab → append the
   result to `messages` → repeat until the model returns text. Cap at ~10 steps.
3. **Guardrails**: never click on a page unless the user asked for that action in this session; ask before
   anything destructive (submit, pay, delete, share). Read the visible page only; never scrape cookies or
   logins. Keep a visible "what I'm about to do" step per action.
4. **Model**: a 3B–8B model that was instruction-tuned for tool calls. A from-scratch 30M model will not
   produce reliable JSON tools no matter how long you train it on 30 h/week.

## Store and distribution (later)

Unpacked is enough for personal use. Chrome Web Store publishing costs a one-time $5 developer registration
and requires a privacy policy: an extension that reads every page's text is a high-scrutiny category. Firefox
can load the same MV3 extension (rename `chrome.*` calls to `browser.*` or add a tiny polyfill).

## Honest budget check

- **Week 1**: load the extension, get the offline stub + a local model answering about the page.
- **Week 2–4**: Cinder trains on TinyStories (practice + a real loss curve). Evaluate honestly.
- **Week 5+**: either (a) fine-tune a small instruct model for "summarise this page" so the assistant's
  replies get good, or (b) build the tool-calling loop on a 3B model. These are the features you'll actually
  notice day to day; Cinder stays the thing you built and understand.
