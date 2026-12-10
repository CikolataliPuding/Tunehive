# Tunehive

Tunehive is a platform for building private AI assistants that specialize in an organization's own data, for places where data must not leave the premises: industrial sites, security teams, university labs. Training and inference run on your own hardware. Tunehive covers the full loop around the training engine: data → fine-tuning → evaluation → versioning → export, with an audit trail of every step.

> **Status: Phase 1, work in progress.** The command line covers the whole loop and has been tested end to end on a 4 GB laptop GPU. The desktop app (Studio) covers the same loop: pick a dataset and a base model, train with live curves, evaluate question by question, create versions and export them, in English or Turkish. A minimal team server (Hub) shows who is online and who is training what, with live progress, and keeps an append-only activity log.

## Contents

- [What works today](#what-works-today)
- [Quick start](#quick-start)
- [Concepts](#concepts)
- [File formats](#file-formats)
- [Architecture](#architecture)
- [Privacy and security](#privacy-and-security)
- [Testing](#testing)
- [Results on real hardware](#results-on-real-hardware)
- [Development](#development)
- [Known limitations and roadmap](#known-limitations-and-roadmap)

## What works today

| Area | What you get |
|---|---|
| Datasets | JSONL, CSV or Parquet files, or a dataset fetched from the Hugging Face Hub, in two formats: instruction (`instruction`, `input`, `output`) and chat (`messages`), detected automatically. Rows are validated with plain-language errors ("The 'output' column is missing or empty in 2 rows"). Common column names (`question`/`answer`, `prompt`/`response`, ShareGPT `conversations`) are mapped, and the preview says so. Each formatted dataset gets a content-hash ID, the same whatever the file type. |
| Validation split | Automatic and deterministic: duplicates are dropped, the same question never lands on both sides, and existing rows keep their side as the data grows. 10% of the data, at least 50 and at most 20% of the examples. A separate validation file also works. |
| Training | LoRA and QLoRA supervised fine-tuning (TRL `SFTTrainer`), loss computed on the answer only, gradient checkpointing, validation loss at 10 points during the run. Training runs in a separate process: a crash or out-of-memory error never takes down the app. |
| Memory check | `tunehive check` estimates GPU memory before you download any weights, calibrated on real measurements. |
| Length check | Before training, the examples are counted with the model's tokenizer. Studio and `tunehive check` say how many are longer than `max_length` (their answers get cut off), how many lose their answer entirely, and which length keeps 95% whole. |
| Advisors | Rule-based checks in Studio (no model, no network) point out likely mistakes where you decide: few examples with many epochs or a large LoRA rank, a learning rate far outside the usual LoRA range, a memory estimate near the GPU's limit, many duplicate rows (settings step, with one-click fixes); validation loss rising while training loss falls (training view, with "Run again with N epochs", and on the evaluation page); an eval set too small to compare runs; a question generation where the checks kept out most pairs. Each rule and its threshold is documented in `tunehive.core.advice`. They only advise; nothing is blocked. |
| Evaluation | Your own eval set, each question with its own check type (`exact`, `contains`, `regex`, `json`, `rouge_l`, `semantic`). The base model, the new candidate and the previous version answer side by side, and the report lists per question what improved and what regressed. |
| Versions | An evaluated run becomes an immutable version (`v1`, `v2`, ...) that pins the adapter and the eval report by SHA-256. |
| Export | A version as a merged standalone model or a LoRA adapter, with a model card and file hashes. |
| Events | Every action is a typed event (`training.progress`, `version.created`, ...), stored in a local log first and sent to the team server when one is connected. Offline, events wait and go out later. |
| Hub | A small on-prem team server: per-user tokens issued by an admin, an append-only activity log, and a team panel (who is online, who is training what, step, loss, time left). Studio and the CLI connect to it. |
| Registry and roles | Submit a version to the Hub; a reviewer (someone else) approves or rejects it, then publishes it; roll back to an earlier version at any time. Roles: admin, reviewer, builder, member. Every step is in the activity log with who did it. |
| Review and fix data | In Studio, open any dataset (also one that fails the checks), see every row with its likely problems explained in plain words (empty, repeated question, very long, very short answer, answer that only repeats the question), fix rows in a form, remove duplicates or empty rows in one click, add rows, and add answers rated 👎 in Chat as rows to fix. Saving writes a new file with a record of what changed; the original never changes. |
| Data analysis | In Studio's dataset step, **Analyze…** shows what a file holds before training or labeling: its kind (instruction, chat, labeled or plain texts), filled columns and their types, repeated and empty rows, text lengths (and how many are longer than training keeps), a rough Turkish/English guess, label counts with an unevenness warning, and on request topic groups (the local embedding model groups similar texts; the words that set each group apart show which labels unlabeled data may need). |
| Labeling | A **Labels** step labels texts from a JSONL, CSV or Parquet file that is fully, partly or not at all labeled: labels in the file are kept, and the label set can grow, be renamed, merged or shrunk at any time. Label many texts at once in a table, or one by one in quick mode (number keys pick a label, Enter accepts the suggestion, S skips, Backspace undoes). A local embedding model suggests labels from the ones already given and shows the least certain texts first. Every change is in an append-only history (who, when, before, after). **Use labels** saves an instruction dataset (the model learns to answer with the label) and holds a fifth out as an eval set with `exact` checks. |
| Personal data | In the dataset step, **Personal data…** scans a file for e-mail addresses, phone numbers, Turkish ID numbers, IBANs and card numbers (the last three checked by their check digits), IP and web addresses, plus your own word lists (names, customer codes) and patterns. Nothing is masked until you choose it: per kind, keep it, mask it (`[EMAIL]`, numbered `[EMAIL_1]` that stays the same for the same value, or partly hidden) or leave out the rows that hold it, with a never-mask list and a choice of columns. The choices are saved as a masking profile. The masked copy goes into the project's `data/` folder and the source never changes; a record keeps the profile and counts, never the values. CLI: `tunehive privacy scan|profile|profiles|mask`. The same check works on an assistant's documents (**Personal data…** in the Documents step, `tunehive knowledge scan|mask`): the passages are masked from the next indexing on, so search, evaluation, served answers and generated questions never see those values, while the document copies stay as added. When a dataset that is not a masked copy holds values that look like personal data, the training setup says so. |
| Knowledge (RAG) | Add PDF, Word and text documents and logs to an assistant; they are split into passages that remember their page (a log's passages, their lines) and indexed with a local multilingual embedding model. Evaluation gives every question its best passages, a version keeps its own copy of the index, and the served assistant answers from the passages and names its sources (document and page) in the API and in Chat. |
| Task templates | Start an assistant from a template (General Q&A, maintenance manual, SOC, course): it sets how answers from the documents are written, the "not found" answer, what generated questions ask about and how they are checked, and suggests model sizes and a preset. Recorded by ID and version in the assistant and its versions. See [Task templates](#task-templates). |
| Answering and feedback | The Hub answers with published versions through an OpenAI-compatible API and Tunehive Chat (a small web page); users rate answers, and the team reads the rated questions and answers to improve the next version. |
| Remote training | Train on a team GPU server: `tunehive-worker` takes queued runs from the Hub (outgoing connections only), streams progress back and returns the adapter. Choose the server in Studio or with `tunehive train --remote`. Without a Hub, train on your own GPU server over SSH: Studio lists the hosts of `~/.ssh/config`, or use `tunehive train --ssh HOST`. |
| Approach advice | The assistant's overview recommends documents only (the base model answers from the documents), fine-tuning, or both, with the reasons in plain words and a button to the next step. The rules are offline and transparent (`tunehive.core.advice.approach`): they weigh the documents and their index, the dataset and approved question pairs, the documents-only evaluation against the newest evaluated run, and what the answers need (exact facts from the documents, or a style, format or behavior). |
| Studio | Desktop app: new-run wizard with data preview and memory check, live training view with loss and validation curves, evaluation screen with answers side by side and version creation, export as a merged model or an adapter, a team panel with your teammates' live training progress, English and Turkish UI. |

## Quick start

### Requirements

- [uv](https://docs.astral.sh/uv/). It installs Python 3.12 and all dependencies.
- Optional: an NVIDIA GPU with CUDA. QLoRA needs one; LoRA also runs on Apple MPS or CPU (slowly).
- Windows, Linux or macOS. Development and GPU tests so far were on Windows 11.

```bash
git clone https://github.com/CikolataliPuding/Tunehive.git
cd Tunehive
uv sync          # first time: downloads PyTorch with CUDA (several GB)
```

### From data to an exported model

```bash
# 1. A project folder and an assistant
uv run tunehive init --name "Maintenance"
uv run tunehive assistant create "Compressor maintenance assistant"
#   -> ID: compressor-maintenance-assistant

# 2. A training recipe (recipes/qwen-qlora.json, see "File formats")
uv run tunehive check recipes/qwen-qlora.json      # will it fit in GPU memory? are examples cut?
uv run tunehive train recipes/qwen-qlora.json --assistant compressor-maintenance-assistant
#   Ctrl+C once: stop after the current step. Twice: stop now.

# 3. Evaluate the run against your own questions, then make it a version
uv run tunehive runs compressor-maintenance-assistant
uv run tunehive evaluate compressor-maintenance-assistant --run <RUN> --eval-set evals/questions.jsonl
uv run tunehive version create compressor-maintenance-assistant --run <RUN>
uv run tunehive versions compressor-maintenance-assistant

# 4. Export for use outside Tunehive (plain transformers can load it)
uv run tunehive export compressor-maintenance-assistant --version v1 --out exports/v1
```

**No training data yet?** An assistant with documents can get a version on day one: a base chat model, without any training, that answers only from the documents (and says so when they don't cover a question). The base model is evaluated with and without the documents on your eval set; the version pins its id, revision and license and keeps its own copy of the search index. Trained versions can follow later; a run is then compared with the latest trained version.

```bash
uv run tunehive knowledge add compressor-maintenance-assistant manuals/*.pdf
uv run tunehive knowledge index compressor-maintenance-assistant
uv run tunehive version create compressor-maintenance-assistant --documents-only \
    --base Qwen/Qwen2.5-1.5B-Instruct --eval-set evals/questions.jsonl
```

`tunehive evaluate ID --documents-only --base MODEL --eval-set FILE` evaluates only; `tunehive version create ID --documents-only` then turns that evaluation into a version. In Studio, pick **No training: a base model with the documents** on the evaluation page.

Other commands: `tunehive events` (the local event log) and `tunehive whoami --set-name "Your Name"`.

### Studio (desktop app)

**Install on Windows** (current user, no admin rights): from a checkout, run

```powershell
powershell -ExecutionPolicy Bypass -File scripts\install-studio.ps1
```

It copies Tunehive to `%LOCALAPPDATA%\Programs\Tunehive`, installs the exact package versions from `uv.lock` into their own environment and adds **Tunehive Studio** to the desktop and the Start menu. Run it again to update; `-Uninstall` removes it (projects, settings and `~\.tunehive` stay). It needs [uv](https://docs.astral.sh/uv/).

**From a checkout** (for development):

```bash
uv run tunehive-studio                 # UI language follows the system
TUNEHIVE_LANG=tr uv run tunehive-studio  # force Turkish (PowerShell: $env:TUNEHIVE_LANG="tr")
TUNEHIVE_THEME=light uv run tunehive-studio  # force the light theme (default: dark)
```

Studio opens the last project or offers to create one. The sidebar follows the workflow: dataset → model → training → evaluation → export. Training, evaluation and export run in subprocesses, so a crash or out-of-memory error never takes Studio down; closing Studio while a job runs asks first and cancels it cleanly. Runs started from the CLI show up in Studio too. Exports go to `exports/` in the project unless you pick another folder. The installed Studio has no console; what libraries print goes to `~/.tunehive/studio.log` (one older log is kept as `studio.log.old` past 5 MB).

### Team server (Hub)

```bash
uv run tunehive-hub user add "Ayşe Yılmaz" --admin   # prints the token once
uv run tunehive-hub serve                             # http://127.0.0.1:8765
```

Each user connects once, with the token their admin gave them: in Studio, click the team server status in the top bar; on the command line, `tunehive hub connect http://hub-host:8765`. From then on Studio sends the open project's events every few seconds and shows the team in the right panel. `tunehive sync` sends a project's events by hand, `tunehive hub status` shows who is online. Other admin commands: `tunehive-hub user list`, `user disable ID`, `user token ID` (a new token; the old one stops working).

#### HTTPS

Beyond one machine, tokens must not travel in clear. Pick one of three ways; the Hub warns when it serves plain HTTP on a non-local address.

- **The Hub's own TLS:** `tunehive-hub serve --host 0.0.0.0 --certfile hub.crt --keyfile hub.key` (PEM files; the key readable only by the Hub's user). The Hub checks that both fit together before it starts.
- **Tailscale:** keep the Hub on `127.0.0.1` and run `tailscale serve --bg 8765` on the same machine. The team reaches it at `https://<machine>.<tailnet>.ts.net` with a certificate every device already trusts, and only from your tailnet.
- **Caddy** (or another reverse proxy): keep the Hub on `127.0.0.1` and let Caddy handle TLS. With a public name, Caddy gets a certificate by itself; on an internal network, `tls internal` uses Caddy's own CA:

  ```
  hub.example.internal {
      tls internal
      reverse_proxy 127.0.0.1:8765
  }
  ```

Clients accept `https://` addresses and always verify the certificate; there is no switch to turn that off. A certificate from your organization's own CA (for Caddy's `tls internal`, its root: `pki/authorities/local/root.crt` in Caddy's data folder) needs that CA on each client: `tunehive hub connect https://hub.example.internal --ca-bundle ca.pem`, `tunehive-worker connect URL --ca-bundle ca.pem`, or **CA certificate** in Studio's team server dialog. The file is copied next to the token (`~/.tunehive/hub-ca.pem`, `worker-ca.pem` for a worker), never into a project, and then it is the only CA trusted for the Hub. A certificate that doesn't verify stops the request with its own message.

#### Limits per user

Every user (and every worker) has request rates and a storage quota, so one runaway client can't slow the Hub down or fill its disk:

| Requests | Default per user | Flag |
|---|---|---|
| Posting events (Studio, the CLI, workers) | 120 a minute, bursts of 60 | `--rate-events N` |
| Uploads: datasets, version packages, training results | 20 a minute | `--rate-uploads N` |
| Submitting and cancelling training jobs | 30 a minute | `--rate-jobs N` |
| Answers (`/v1/chat/completions`, Tunehive Chat) and ratings | 30 a minute | `--rate-chat N` |

Over the limit, the Hub answers `429` with `Retry-After` and the `hub.rate_limited` message key. Studio keeps the events in its offline queue and sends them when the wait is over, without showing an error; a worker waits and retries, so a result is not lost; the CLI says to try again in a moment. Reading (the team panel, the activity log, downloads) is not limited. `0` turns a limit off, and the Hub says so when it starts. Buckets live in memory: a restart forgets them.

Uploaded files count against whoever uploaded them, a training result against the job's owner. The default quota is 50 GiB per user (`--quota 200GB`, `--quota 0` for none). An upload that would go over is refused before it is stored (`413`, `hub.quota_exceeded`), also when it doesn't announce its size. `tunehive-hub usage` shows what each user stores, and what in the files folder counts for nobody (files stored before quotas, for example). Every request body has a maximum: 2 MB, and 4 GiB for file uploads.

### Tunehive Panel: training on your phone

`http://hub-host:8765/panel/` is a small page for phones that installs like an app ("Add to Home Screen"). It shows who is training what, live progress with ETA and loss, where each run trains (a team server, or the member's own computer), a loss chart per run, the team's online status and recent activity. It can cancel your own remote jobs. It is English or Turkish, following the browser's language.

Runs on a team server keep going, and stay visible, after the PC that started them is switched off. The panel sees what the Hub sees: runs started in Studio while it is connected to the Hub, and remote jobs. SSH runs (#21) only reach the Hub through the PC that started them, so they are not visible while it is off.

Your phone has to reach the Hub. On the same network that works directly. Away from it, use a private network such as Tailscale or WireGuard rather than opening the Hub to the internet. `tailscale serve` also gives the Hub the HTTPS that installing the page needs.

To host the page on another site, such as a subdomain of your own on Cloudflare Pages, or Vercel. The build writes `_headers` and `vercel.json` with the Hub's security headers:

1. Run `uv run python scripts/build_panel.py`.
2. Deploy `dist/panel` as a static site. For example, `npx wrangler pages deploy dist/panel --project-name tunehive-panel`; then add the subdomain under the project's Custom domains.
3. Allow that site on the Hub with `tunehive-hub serve --panel-origin https://panel.example.com`.

At sign-in the page asks for the Hub's address. The hosting site only serves the page's files: your data and token go straight from the phone to the Hub.

### Roles, review and publishing

Every Hub user has a role: **admin** (everything, including users), **reviewer** (approve, reject, publish, roll back), **builder** (train, also on team servers, and submit versions; the default) or **member** (use published assistants). `tunehive-hub user add NAME --role reviewer` sets it, `tunehive-hub user role ID ROLE` changes it.

A version goes from a project to the team in the **Publish** step of Studio (or `tunehive version submit ASSISTANT --version v3`). It travels as a package: the version record, its evaluation report and the adapter, with a SHA-256 for every file; the Hub checks each one and that the adapter is the one the version pinned. A reviewer approves or rejects it (with an optional note), then publishes an approved version; the version published before is retired and can be published again later (a rollback). Nobody approves their own version, except an admin, and that is recorded as self-approved. On the command line: `tunehive registry [list ASSISTANT]`, `tunehive registry approve|reject|publish ASSISTANT VERSION [--note TEXT]`, `tunehive registry rollback ASSISTANT --to VERSION`.

Each step is an event in the activity log (`version.submitted`, `version.approved`, `version.rejected`, `version.published`, `version.rolled_back`) with who did it, so a published version is traceable to its data, run, evaluation, submitter and approver. Review notes stay in the registry, not in events. Versions never change on the Hub: submitting the same package again is harmless, a different one with the same ID is refused.

### Answering: OpenAI-compatible API and Tunehive Chat

Start the Hub with `--answer` and it answers with each assistant's **published** version:

```bash
uv run tunehive-hub serve --answer [--models-dir DIR] [--device auto|cuda|mps|cpu]
```

- **Tunehive Chat** at `http://hub-host:8765/chat`: sign in with your Hub token, pick an assistant, ask, and rate answers 👍/👎 with an optional comment. English or Turkish, from the browser's language.
- **OpenAI-compatible API** at `http://hub-host:8765/v1`: `GET /v1/models` lists published assistants, `POST /v1/chat/completions` answers (the model is the assistant ID, the API key is your Hub token; streaming is not supported yet). Existing OpenAI client libraries work with `base_url` set to the Hub.

The Hub starts a separate serving process for the version asked for: the base model with the version's adapter, formatted like its training data, with the same loading code as evaluation. It listens on 127.0.0.1 only, with a fresh secret each start; a crash there never takes the Hub down, and it exits by itself if the Hub is gone. One version is loaded at a time. The engine behind this link is replaceable (llama.cpp, vLLM or Ollama are open options).

Ratings become `feedback.received` events with the rating only. Questions, answers and comments stay in the Hub's database, where builders and reviewers can read them (`GET /api/v1/feedback`) for the assistant's next dataset.

### Knowledge: an assistant's documents

```bash
uv run tunehive knowledge add maint-assistant manual.pdf procedures.docx notes.md
uv run tunehive knowledge add soc-assistant auth.log firewall.log.1 events.jsonl
uv run tunehive knowledge index maint-assistant          # embeds every passage (CPU)
uv run tunehive knowledge search maint-assistant "How often is the oil filter changed?"
uv run tunehive knowledge list maint-assistant
```

Documents are read locally (PDF page by page, Word with its tables, text files in UTF-8 or the Turkish Windows encoding) and kept as copies in the assistant's `knowledge/` folder. They are split into passages of about 900 characters along paragraph boundaries; every passage remembers its document and page, and carries its document's heading (the first lines of its first page), which is embedded with it: a passage deep in a report rarely says which report it is. The index uses the same small multilingual model as `semantic` checks, pinned, on the CPU, with exact cosine search, enough for thousands of pages. Scanned PDF pages (no text layer) are read with OCR on this computer: pages are rendered with PDFium and read by [Tesseract](https://github.com/tesseract-ocr/tesseract) in Turkish and English. Only pages without text are read this way, each keeps its page number, and the knowledge manifest records which pages were OCR'd and by which Tesseract version. Tunehive never downloads Tesseract: install it yourself (Windows: the UB Mannheim installer with Turkish ticked; Linux: `tesseract-ocr` and `tesseract-ocr-tur`). It is found on `PATH`, in its usual Windows folder, or through `TUNEHIVE_TESSERACT`; `TUNEHIVE_OCR_LANGUAGES` changes the languages (default `tur+eng`).

**Logs.** `.log`, `.out`, `.err`, `.jsonl` and `.ndjson` files, and rotated logs such as `app.log.1` or `app.log.2026-12-05`, are read as logs: in UTF-8, the Turkish Windows encoding or UTF-16 (what Windows PowerShell writes), with terminal colour codes, NUL bytes and other control characters removed, and every line kept where it was. A log is split into passages of whole lines (about 900 characters and at most 40 lines, with a little overlap); a quiet period of more than 10 minutes between two time-stamped lines (ISO 8601, `05.12.2026 14:03:22`, syslog and web server time stamps) starts a new passage, so one passage doesn't join two unrelated incidents. Each passage cites its line range ("auth.log, lines 120-180") in the prompt, in Studio's search results and in Chat. Logs larger than 20 MB are refused with a message: add the part that matters, since indexing tens of thousands of passages takes hours on a CPU. `.txt` files stay text documents. Logs added before this (as text) are split as logs at the next indexing; knowledge without logs keeps its knowledge version.

**Answering with the documents.** Once an assistant's documents are indexed, everything uses them the same way:

- *Passages per question:* up to 8, within 5,000 characters, best first, each labelled with its document, page and heading; a passage that repeats one already chosen (the same report saved as DOCX and PDF) is skipped. These settings are stored with the index, so a version keeps answering the way it was evaluated; indexes built before keep 4 passages within 3,500 characters.
- *Evaluation:* every eval question without its own `input` gets the best passages as context, for the base model, the run and the previous version alike, so the report measures the assistant as it will answer. If the documents changed since indexing, evaluation stops and asks you to index again; the report records the knowledge version.
- *Versions:* creating a version copies the index into the version (write-once), so a version keeps answering with the documents it was evaluated with. If the documents changed after the evaluation, the version is refused until the run is evaluated again.
- *"I don't know":* if even the best passage is far from the question (match score below 0.23, measured on Turkish questions: every question the documents answered scored at least 0.24, 11 of 14 unrelated ones scored lower), the assistant answers that it couldn't find it in the documents instead of letting the model guess, in evaluation and serving alike. Studio writes that answer in its UI language; the CLI takes `--not-found-answer` and `--min-score`. Both travel with the index into every version.
- *Serving and Chat:* the version's package carries its index; the serving process finds the passages for each question, puts them where the training format puts context, and returns them as sources (`tunehive.sources` in the API: number, document, page, score, and `lines` for a log). Chat shows them under the answer.

**Personal data in the documents.** `tunehive knowledge scan ID [--profile NAME]` counts personal data in the passages (with the document and page of each example) and changes nothing; `tunehive knowledge mask ID --profile NAME` masks it in the passages from the next indexing on (`--off` stops). Masking uses the same profiles as datasets: a numbered stand-in such as `[NAME_2]` is the same value in every document, and a passage holding a value to leave out is left out. The index records the profile and how many values were masked, never the values; the copies in `knowledge/documents/` stay as they were added.

Like a dataset version, a **knowledge version** is derived from the documents' hashes, the passage settings, the embedding model and the masking profile, if any: the same documents always give the same knowledge version. The `knowledge.indexed` event carries counts and that ID only, never document names or text.

On 40 Turkish passages from WikiRAG-TR, the right document was in the top 5 results for 35 of 40 questions (top 1: 27). On 31 real lab reports (Turkish and English, many on similar experiments), headings, more room and skipping repeats put the passage with the answer in the context for 5 of 9 questions instead of 2.

**Questions from the documents.** With no dataset or eval set yet, a local chat model can write question and answer pairs from the documents:

```bash
uv run tunehive questions generate ID --base Qwen/Qwen2.5-1.5B-Instruct --count 50
uv run tunehive questions show ID          # the kept pairs; --all also shows the ones kept out
uv run tunehive questions list ID
```

It runs in its own process like training (progress, Ctrl+C keeps what was written) and stops once `--count` pairs pass the checks. Passages come in a fixed order spread over the documents; each passage's pairs go either to training or to evaluation (`--eval-share`, default 20%), so an eval question never tests a passage that was trained on, and a training passage that repeats an evaluation one (the same report as DOCX and PDF) is not used. A pair is kept out, with the reason recorded, when a number in its answer or most of its words are not in what the model was shown (`number_not_in_passage`, `not_in_passage`), when the question only makes sense next to its passage ("this experiment", `needs_context`), when it asks about references, authors or names (`about_sources`), or when it repeats another question or a training question repeats an eval one. Every pair keeps its document, page and passage, and starts as `pending`: nothing is used for training or evaluation until a person approves it. Pairs stay in `assistants/ID/questions/`; the `questions.generated` event carries counts only.

In Studio, the **Questions** tab (Prepare, next to Documents) does the same with a progress bar, then lists the pairs with their source and status. Select pairs to approve or reject them, or rewrite one ("Save and approve" keeps what the model wrote and who changed it); the checks' rejects are hidden unless asked for, and can still be approved. **Use approved pairs** writes the approved training pairs as an instruction dataset and the approved evaluation pairs as an eval set into the project's `data/` folder, and picks them for the next run and evaluation. An eval answer with numbers is checked by its numbers (a regex that accepts a decimal comma or point); other answers by ROUGE-L.

On the 31 lab reports, Qwen2.5-1.5B wrote 45 pairs from 26 passages; the checks kept 20 (20 too vague, 4 about sources, 1 not in the passage). Most of the 20 ask about the reports' content (laws, error sources, measured values), a few are trivial ("How many mL at step 8?"), which is what the review is for. A larger model on a team server will need less of it.

### Task templates

A task template is a ready starting point for a common kind of assistant, chosen when the assistant is created:

| Template | ID | Answers | Base models | Preset | Eval checks for generated questions |
|---|---|---|---|---|---|
| General Q&A over documents | `general-qa` | Tunehive's defaults: only from the passages, names them, says when they don't cover it | 0.5B–8B | Balanced | numbers by regex, else ROUGE-L |
| Maintenance manual assistant | `maintenance-manual` | short, numbered steps, values and part numbers copied exactly, safety warnings repeated | 1.5B–8B | Balanced | numbers by regex, else ROUGE-L |
| Security operations (SOC) assistant | `soc-assistant` | short, follows the runbook's order, never invents indicators, commands or hosts, names severity and escalation | 3B–14B | Best quality | numbers by regex, else meaning (`semantic`) |
| Course assistant | `course-assistant` | plain language for students, names the lecture or page | 0.5B–4B | Balanced | numbers by regex, else meaning (`semantic`) |

```bash
uv run tunehive assistant templates                                  # what each one sets
uv run tunehive assistant create "Pump manual" --template maintenance-manual
```

In Studio, **New assistant** has a template list (General Q&A is preselected; "No template" starts empty). The overview then shows the template's guide and example questions, and the training setup starts with its preset and says which model sizes it suggests.

What a template changes, and where it is recorded:

- *Answers from the documents:* the template's answer style becomes the instruction in front of the passages, and its not-found answer ("The manuals don't cover this. Ask the maintenance supervisor before going ahead.") replaces Tunehive's. Both are stored with the search index when the documents are indexed, so every version made from it keeps its own copy and answers the way it was evaluated, even after the template changes. They apply to answers with documents; a fine-tuned version without documents answers as it was trained.
- *Questions from the documents:* the template's focus ("Prefer questions a technician asks on the job: procedures, intervals, torque values ...") is added to the question-writing prompt, which otherwise stays the same (`qa-v2`). The generation record stores the prompt ID, the focus and the template.
- *Eval sets from approved questions:* the template picks the check types (`regex` or `rouge_l` for answers with numbers, `rouge_l` or `semantic` for others).
- *Training:* only advice. The preset and model sizes are a starting point; the run records the settings it really used.

`assistant.json` records the template as an ID and a version (`{"template_id": "maintenance-manual", "version": 1}`), and so does every version record. Templates are JSON files in `src/tunehive/core/templates/builtin/`, one per template version (`<id>-v<version>.json`): a change is a new file with the next version number, and old versions stay, so an assistant keeps the template it was made with. Assistants made without a template, or before templates existed, work as before, and their files don't change. Texts people read (title, summary, guide, examples, the not-found answer) are English and translated in Studio (`--sync-core` lists them for the translation tool); texts the model reads (answer rules, question focus) stay in English like Tunehive's other prompts. Like before, Studio writes the not-found answer in its UI language and the CLI in English (or `--not-found-answer`).

### Training on a team server

A GPU server runs `tunehive-worker`. It only connects **out** to the Hub, so the server needs no open ports:

```bash
# on the Hub (admin)
uv run tunehive-hub worker add "Lab GPU"              # prints the worker token once
# on the GPU server
uv run tunehive-worker connect http://hub-host:8765   # asks for the worker token
uv run tunehive-worker run                            # takes queued runs until Ctrl+C
```

Then anyone on the team can train there. In Studio, pick the server under **Train on** in the training step; on the command line, add `--remote` (and optionally `--worker NAME`) to `tunehive train`. The dataset is uploaded to the Hub once (content-addressed and hash-checked), the run is queued, a free server takes it and trains with the same training subprocess Studio uses, and its events stream back: the training view, the team panel and the activity log show it like a local run. Studio can be closed meanwhile; when it opens again it picks the run up. When the run has finished, the adapter, run record and log come back into the project, hash-checked, and evaluation, versions and export work as usual. `tunehive workers` lists servers, `tunehive remote status|follow|cancel RUN` handles a run.

A server without internet access can keep models in `--models-dir` as `<org>/<name>` folders. Datasets and results are stored next to the Hub database (`--files`). Training jobs ask Windows to stay awake, also on Modern Standby laptops, so a run doesn't stop when the screen turns off.

## Concepts

- **Project:** a folder with `tunehive.json`. It holds assistants and the local event log.
- **Assistant:** what you manage, for example "Compressor maintenance assistant". You manage assistants, not training runs.
- **Run:** one training job. It produces a candidate.
- **Version:** an immutable release = dataset version + run + evaluation report.
- **Eval set:** your own test questions with expected answers or checks.
- **Event:** every action is recorded as a typed, schema-versioned event.

Project layout on disk:

```
my-project/
  tunehive.json
  .tunehive/events.sqlite              local event log (offline queue for the team server)
  assistants/<assistant-id>/
    assistant.json
    runs/<run-id>/                     config.json, run.json, train.log, adapter/, eval_report.json
    versions/v1/                       version.json + eval_report.json (read-only)
```

Your identity (a stable user ID and a display name you can change) lives in `~/.tunehive/identity.json`, not in the project. `$TUNEHIVE_HOME` overrides the folder.

## File formats

### Training recipe

Paths are relative to the recipe file. The project fills in `output_dir`, `assistant_id` and the user.

```json
{
  "model": {"source": "hf", "ref": "Qwen/Qwen2.5-0.5B-Instruct"},
  "dataset_path": "../data/maintenance.jsonl",
  "method": "qlora",
  "num_epochs": 3,
  "batch_size": 4,
  "max_length": 512,
  "learning_rate": 0.0002,
  "lora": {"r": 16, "alpha": 32, "dropout": 0.05, "target_modules": "all-linear"},
  "validation": {"passes": 10, "split": {"fraction": 0.1, "min_examples": 50, "seed": 0}}
}
```

A local model folder works too: `"model": {"source": "local", "ref": "../models/my-base"}`.

### Datasets

JSONL (one example per line), CSV with a header row, or Parquet. In JSONL:

```jsonl
{"instruction": "What does the red light mean?", "input": "", "output": "Oil pressure is too low."}
{"messages": [{"role": "system", "content": "You are a maintenance assistant."},
              {"role": "user", "content": "How often is the air filter replaced?"},
              {"role": "assistant", "content": "Every 500 operating hours."}]}
```

Chat examples are trained on the last assistant reply, rendered with the base model's own chat template. In CSV, a `messages` cell holds the conversation as a JSON list.

Columns named `question`/`prompt`/`query`, `answer`/`response`/`completion`/`target` and `context`, or a ShareGPT `conversations` column (`from`/`value`), are mapped to these formats; the preview lists the mapping. Files that already use `instruction` or `messages` are never changed.

A Hugging Face dataset is fetched once, on request (`tunehive dataset fetch org/name --split train`, or "From Hugging Face…" in Studio). The copy goes to the project's `data/` folder as Parquet, with a `.source.json` noting the repository, the exact commit and the license. Runs, versions and model cards record that source. Training always reads the local copy, so changes upstream never change a version. `tunehive dataset preview FILE` checks any dataset file.

### Eval sets

```jsonl
{"prompt": "Air filter interval?", "reference": "Every 500 operating hours.", "check": "rouge_l"}
{"prompt": "Oil filter interval in hours?", "keywords": ["2000"], "check": "contains"}
{"prompt": "Answer in JSON", "check": "json"}
{"prompt": "Max pressure?", "pattern": "^\\d+ bar$", "check": "regex"}
{"prompt": "How do I check the belt?", "reference": "Check tension, replace if worn.", "check": "semantic"}
{"prompt": "Max pressure?", "input": "The pump runs at up to 10 bar.", "keywords": ["10"], "check": "contains"}
```

`input` gives the question its context (a passage from a manual, for example). It goes where the training data's `input` column went, so models trained on question + context data are tested the same way. `examples/evals/` has two ready sets: `alpaca-2k-en.jsonl` for `mhenrichsen/alpaca_2k_test` and `wikirag-tr.jsonl` (Turkish questions with context, including four where the context lacks the answer and the model should say so) for `Metin/WikiRAG-TR`; `alpaca-2k-en+wikirag-tr.jsonl` is both together, for a model trained on both datasets.

Pick the check that matches the question. **`semantic` does not catch wrong numbers:** an embedding model rates "every 500 hours" and "every 2000 hours" as nearly identical. Use `contains` or `exact` for numbers, units and dates. `semantic` uses a small multilingual model on the CPU (`paraphrase-multilingual-MiniLM-L12-v2`, about 470 MB, downloaded on first use).

## Architecture

### Training on your own server over SSH

Have a GPU box but no Hub? Train on it over SSH. Tunehive uses the OpenSSH client with your own `~/.ssh/config` and keys (or agent); it never asks for, stores or sees a password. The server needs Linux, [uv](https://docs.astral.sh/uv/) and the same Tunehive version as your computer:

```bash
uv run tunehive ssh hosts                 # the hosts in your ~/.ssh/config
uv run tunehive ssh setup gpu-box         # install this Tunehive there (uv tool install; once per update)
uv run tunehive ssh check gpu-box         # reachable? which GPU, how much memory and disk?
uv run tunehive train recipe.json --assistant ID --ssh gpu-box
```

In Studio, the hosts appear under **Train on** in the training step as "My server over SSH". Choosing one checks the server and shows its GPU; the memory estimate then uses that GPU. If Tunehive is missing or another version, **Set up Tunehive there** installs it. Errors are plain: the server can't be reached, the login was refused (keys only), the host key is unknown, there is no GPU for QLoRA, Tunehive is missing.

The dataset goes to the server over the SSH connection, hash-checked, and the run starts **detached** from the SSH session in the usual training subprocess. Its events are kept on the server and read back into the local event log, so the training view and the run list show it like a local run. A dropped connection, a closed Studio or Ctrl+C in the CLI doesn't stop training: Studio picks the run up when it opens again, and `tunehive remote follow RUN` reattaches. Cancelling (`tunehive remote cancel RUN` or the Cancel button) creates the run's cancel file on the server. When the run has finished, the adapter, run record and log come back hash-checked, and the run's files are removed from the server. If the server stops without a result (a reboot), the run ends with `training.failed`.

A server without internet access can keep models in `~/.tunehive/models/<org>/<name>`. `tunehive ssh setup` builds a wheel from your source checkout and the server downloads the dependencies (PyTorch and others) from PyPI; on an offline server, install the same version yourself with `uv tool install`.

```
Studio (PySide6)  ── job callbacks → Qt signals ──┐
CLI (tunehive)                                    ├─▶ tunehive.core (no Qt, no server)
                                                  │     datasets · models · training ·
Training / evaluation subprocess ◀── jobs ────────┘     evaluation · assistants · export
        │ JSON-line events on stdout
        ▼
Local event log (SQLite) ── HubClient (httpx2) ──▶ Hub (FastAPI + SQLite)
        offline queue: sent when the Hub is reachable     tokens · activity log · team panel
```

- **`tunehive.protocol`:** pydantic schemas for all events, shared by every component. They are versioned, allow-listed (unknown fields are rejected) and immutable.
- **`tunehive.core`:** all logic, usable from scripts and tests without Qt.
- **Jobs (`tunehive.core.jobs`):** training and evaluation run as subprocesses. The child writes only protocol lines to stdout: events, then a final result. Everything libraries print goes to stderr and the log file. Cancelling works through a cancel file, **not stdin**: on Windows, a thread blocked reading a stdin pipe deadlocks the child, which we hit and reproduced. If the child dies without a final event, the parent reports the failure on its behalf.
- **Worker (`tunehive.worker`):** heartbeats every 5 seconds; when idle it claims the oldest queued job, downloads its dataset (hash-checked), trains it in the usual training subprocess, forwards events every 2 seconds, and uploads a zip of the result with its hash. A cancel arrives with the heartbeat. A worker silent for 3 minutes fails its job (`job.worker_lost`), and the Hub tells a returning worker to stop.
- **SSH (`tunehive.core.ssh`):** `ssh` in batch mode (keys only, connect timeout, keepalives). On the server, `tunehive-worker ssh probe|upload|start|events|cancel|result|clean` answers with prefixed lines like a job subprocess. `start` launches a runner in its own session that trains in the usual subprocess, appends events to a file, touches a heartbeat file and writes a result file at the end. The client long-polls `events --after N`, storing what it has read in the run's `ssh.json`, so it can reattach at any time; a runner whose heartbeat stops for 2 minutes is reported as lost.
- **Hub (`tunehive.hub`):** FastAPI over SQLite (PostgreSQL later). It takes the user from the token and ignores the `actor` a client sends, and it adds its own receive time and sequence number: client clocks are not trusted for ordering. The activity log is append-only, enforced by SQLite triggers. Sending a batch twice is harmless (events are deduplicated by ID), so the client marks events as sent only after the Hub confirmed them.
- **Studio (`tunehive.studio`):** the UI thread never blocks. Loading projects and detecting the GPU run on a thread pool, and job events reach widgets as Qt signals. A navy dark theme (default) and a light theme, switched from the top bar and used from the next start. Every string goes through Qt translation, and numbers follow the UI locale ("1,18" in Turkish).

## Privacy and security

- Nothing is uploaded and there is no telemetry. Downloads (base models, the embedding model) happen only when you use them; `HF_HUB_DISABLE_TELEMETRY` is set for jobs.
- Events carry metadata only: model IDs, dataset names and row counts, hyperparameters, metrics. Never dataset rows, prompts, generated answers or file paths. The schemas reject values that look like local paths (`C:\Users\...`, `/home/...`).
- Failure events carry a message key, not raw error text, because tracebacks can contain paths.
- Models are loaded only from `safetensors`. Pickle-based weights are refused, because they can run code.
- Versions are written once (exclusive create, read-only files) and pin the adapter by SHA-256. Export refuses an adapter that changed afterwards.
- The Hub receives events only, so metadata only. It stores tokens as SHA-256 hashes, never logs them, and Studio keeps its token in your user folder (`~/.tunehive/hub.json`), never in a project. Every request is validated against the same allow-listed schemas; errors are message keys that never echo the request; request bodies are capped at 2 MB (uploads at 4 GiB and the user's storage quota); event posting, uploads, jobs and answers are rate-limited per user; clients verify the Hub's HTTPS certificate, optionally against your own CA; there are no interactive API docs to expose.
- Remote training sends the dataset file to the team's own Hub and server, only when someone chooses a server, never elsewhere. Jobs carry settings and a content hash, never paths; a model must come from Hugging Face or the server's own models folder. Worker tokens are separate from user tokens (`thub_w_`), a worker can only report events of the run it was given, and those events are stored with the submitting user as actor. Uploads are capped (4 GiB), streamed and hash-checked; results are unpacked with an allow-list (the adapter folder, the run record, the log; no absolute paths, `..` or links).
- Training over SSH sends the dataset only to the server you choose, over your own SSH connection. `ssh` runs with `BatchMode=yes`, so it never prompts for a password or accepts an unknown host key. Host names are allow-listed (an alias or `user@host`, never anything that looks like an option) and passed after `--`; every argument sent to the server is shell-quoted. The server picks every path itself from the run ID (allow-listed characters); the client never sends a path. Datasets are capped at 4 GiB and hash-checked, results are hash-checked and unpacked with the same allow-list as Hub results.
- Tunehive Chat loads only the Hub's own files under a strict Content-Security-Policy (no inline scripts, no other origins, no framing); answers are shown as text, never as HTML. The token stays in the browser tab's session storage. The serving process listens on 127.0.0.1 with a per-start secret.
- FastAPI depends on the OpenTelemetry *API* package, which does nothing by itself. A test makes sure no OpenTelemetry SDK or exporter is installed.
- Every run record stores what is needed to reproduce it: the full config, dataset hash and template, base model revision and license, split seed and validation example hashes, and the versions of torch, transformers, peft, trl, datasets and accelerate.

## Testing

```bash
uv run pytest                     # everything (about 10 minutes on a laptop)
uv run pytest -m "not slow"       # skip the 18 subprocess tests (faster)
```

There are **906 tests**, and they run on the CPU without downloading anything. A tiny two-layer GPT-2 model with its own small tokenizer is built locally for each test session. Qt tests run offscreen, so no display is needed. Eighteen tests are marked `slow` because they start real subprocesses (several of them drive Studio through a full training run, evaluation or export).

| Area | Tests | What they cover |
|---|---|---|
| Event protocol | 32 | Every event type round-trips through JSON; unknown fields, unknown schema versions, naive timestamps, NaN losses and local file paths are rejected. |
| Datasets, labeling and personal data | 109 | JSONL, CSV (line breaks inside cells) and Parquet giving the same dataset ID, column mapping, Hugging Face fetching with provenance (no network: a fake loader), refused repository IDs; both formats, error messages with row counts, Turkish text, dataset IDs; split sizes, determinism, stability as data grows, no question on both sides, conversations kept whole; data analysis, row review and fixes; labels, their history and suggestions; personal data detectors with their check digits (ordinary numbers left alone), masking styles, profiles and masked copies; personal data masked in documents' passages, and the quick check behind the training setup's note. |
| Evaluation | 38 | Every check type; our own ROUGE-L, including Turkish letters (which `rouge-score` drops); eval set validation; improved/regressed with a tie margin; summaries carry no question text; generation stays inside the model's context window. |
| Assistants, versions and templates | 43 | Projects, assistant IDs from Turkish names, recipes, run listing; train → evaluate → v1 → v2 end to end; read-only version files; stale reports refused; task templates, their versions and what they set. |
| Training | 46 | Real (tiny) LoRA training in process: event order, no path leaks, run records, cancel, chat data, periodic validation; the progress throttle; training from a Parquet file; rebuilding a run's curves from its events; dataset preview, length check and model inspection for the wizard. |
| Jobs and export | 12 | Evaluation and export in real subprocesses, cancelling them, a crashing worker reported as a failure; **batched generation gives the same answers as one by one**; the merged export gives the same output as base model + adapter; a cancelled export leaves no folder behind. |
| Model sources and memory | 20 | Local and Hugging Face model IDs, license from model cards, parameter counts from safetensors headers, memory estimate rules, plain-language errors. |
| Knowledge and generated questions | 109 | PDF, Word, text and log reading (encodings, OCR, line ranges), passages and their headings, the index and search, the "not found" answer, knowledge versions copied into versions; question generation, its checks and the split between training and evaluation passages. |
| Advisors | 67 | Every advisor rule and its threshold, and the approach advice (documents, fine-tuning or both). |
| Training over SSH | 73 | Hosts from `~/.ssh/config` (Include, no patterns), host names that could be options or shell refused, `ssh` in batch mode with `--`, connection errors as plain messages, a missing or other Tunehive, QLoRA without a GPU; with a fake `ssh`: the dataset and settings sent (no paths), hash and run ID checks on the server, events read once across reconnects, a lost runner and a cancel still ending the run, a damaged result refused, setup with uv; end to end with the real detached runner training the tiny model. |
| Event log, sync and client security | 46 | Idempotent appends, ordering, the unsynced queue for the Hub; sending and retrying; HTTPS and limits on the client side; what Studio, the CLI and a worker refuse from a server they don't fully trust (for example unsafe paths in a result archive). |
| Hub, worker and serving | 151 | The API with FastAPI's test client: tokens required and stored only as hashes, the actor taken from the token, duplicates ignored, paging, the append-only log (triggers refuse UPDATE and DELETE), invalid events refused without echo, batch and body limits, rate limits and quotas, presence and the team panel, the phone panel, the registry (submit, approve, publish, roll back), remote jobs and the worker, the serving process, no telemetry exporter. |
| Studio | 142 | Both themes (same color keys, no stray colors), background tasks reporting on the UI thread, Turkish UI text and number format, **every UI string and core error message translated** (re-extracted with `lupdate` in the test), every page and dialog; end to end from the main window: a run trained and reopened, closing Studio cancels a run, a run evaluated in a subprocess and turned into v1, a version exported, remote and SSH runs followed, personal data masked into a new dataset and in the documents; syncing with the Hub and keeping events local while it is unreachable. |
| CLI and start page | 18 | Commands, plain-language errors, output formatting; Hub connect, status and sync; privacy and SSH commands; the CLI and Studio start without importing torch; the web start page. |

The subprocess tests guard the problems we actually ran into: the Windows stdin deadlock, cancelling via the cancel file, and a killed child still producing a `training.failed` event.

Checks that run alongside the tests:

```bash
uv run ruff check . && uv run ruff format --check .
uv run mypy                                     # strict mode, src and tests
uv run python scripts/update_translations.py --check
```

## Results on real hardware

Measured on an NVIDIA RTX 3050 Ti Laptop GPU (4 GB) with `Qwen/Qwen2.5-0.5B-Instruct` and QLoRA.

**Memory estimate vs. measurement** (max_length 512, full-length examples, gradient checkpointing). The estimate is deliberately a little high:

| Batch | Measured peak (PyTorch) | `tunehive check` estimate |
|---|---|---|
| 1 | 1.06 GB | 1.65 GB |
| 2 | 1.62 GB | 2.23 GB |
| 4 | 2.71 GB | 3.41 GB ("tight") |

The CUDA context, about 0.4 GB, comes on top of the measured peak. With Qwen's 152k-token vocabulary, the logits take most of the memory.

**A full loop on 120 synthetic Turkish maintenance conversations and 8 eval questions:**

| | Pass rate (binary checks) | ROUGE-L | Semantic |
|---|---|---|---|
| Base model | 25% | 0.115 | 0.301 |
| v1 (1 epoch, val loss 0.45) | 50% | 0.379 | 0.498 |
| v2 (3 epochs, val loss 0.08) | 25% | 0.504 | 0.629 |

v2 scored better on average but **regressed on the JSON-format question**: three epochs of domain data cost some instruction following. The per-question report shows this; a single average would hide it. The exported v2 loads in plain transformers. It also showed the limit of the `semantic` check: it answered "500 hours" where the data says 2000, and the semantic score barely noticed.

**Evaluation speed:** batched generation (8 questions per batch) cut the same evaluation from 209 s to 86 s. On the GPU, 4-bit and bf16 numerics with padding can change an answer slightly (one base-model answer differed), so the batch size is recorded in every report.

## Development

- Python 3.12, `uv`, `ruff`, `mypy --strict`, `pytest`.
- UI: `pyside6-essentials` (LGPL). Not PyQt, and not the `pyside6` meta package, whose add-ons include GPL modules such as Qt Charts. Charts use pyqtgraph (MIT).
- After changing UI strings, run `uv run python scripts/update_translations.py` and translate the new entries in `src/tunehive/studio/translations/tunehive_tr.ts` (by hand or with `pyside6-linguist`).
- Source code, comments and UI source strings are in English; translations come through Qt.

```
src/tunehive/
  protocol/      event schemas
  core/          datasets, models, training, evaluation, assistants, export, jobs, eventlog
  studio/        PySide6 app, theme, translations
  hub/           FastAPI team server, its store and admin CLI
  cli.py         tunehive command
tests/           mirrors src/, plus fixtures/
scripts/         update_translations.py
```

## Known limitations and roadmap

**Phase 1, still to do:**

- Hub: push the team panel over WebSockets instead of polling every 5 seconds; show the team's activity log in Studio; PostgreSQL for larger teams.

**Known limitations:**

- Only the last assistant reply of a multi-turn conversation is trained.
- The memory estimate assumes every example is `max_length` long and was calibrated on one model and one GPU.
- Training cannot be paused, only cancelled (pausing needs checkpoints).
- Switching the theme takes effect after restarting Studio.
- Studio runs one job at a time (training, evaluation or export): each loads a model, and on a small GPU or laptop they would not fit side by side.
- Evaluation and export show elapsed time but no progress percentage yet.

**Phase 2, still to do:** streamed answers; more than one model loaded at a time; choosing the serving engine (llama.cpp, vLLM or Ollama); feedback and the registry's activity inside Studio.

**Later phases:** document ingestion, local RAG, presets for non-experts (Phase 3); air-gapped installer, signed artifacts, SSO (Phase 4).

## License

MIT, see [LICENSE](LICENSE). Dependencies keep their own licenses: Studio uses PySide6 (LGPL) and pyqtgraph (MIT), not PyQt or Qt Charts (GPL); scanned PDF pages are rendered with pypdfium2/PDFium (Apache-2.0 or BSD-3-Clause) and read by Tesseract (Apache-2.0), which runs as a separate program you install yourself and is neither linked nor bundled; base models and datasets have their own licenses, which Tunehive records for every run and version.
