# CEO Chatbot
Project setup helper (LLM chatbot) for CEO

A chatbot that answers questions about Collect Earth Online by retrieving
relevant sections from the official documentation, then having a language
model summarize them.

## What this repo does

The system has three jobs that run independently:

1. **Extract** - copies the latest CEO docs into a Google Cloud Storage bucket.

2. **Pipeline** - reads the docs from GCS, splits them into chunks, computes
   numerical embeddings, and saves a searchable index back to GCS. Runs after
   extract, or whenever you want to rebuild the index.
3. **Chatbot** - a web service that downloads the index from GCS and answers
   user questions by searching the index and asking a language model (LLM) to
   summarize the matching chunks. The LLM can be a hosted service such as
   Gemini or DeepSeek, or a model running on your own GPU.

# 🧱 Repository layout

This repo is a [uv workspace](https://docs.astral.sh/uv/concepts/projects/workspaces/):
one git repo holding multiple Python projects that share a single lockfile but
each have their own `pyproject.toml` and dependency list. The three jobs above
map to three workspace members, plus a small shared library:

- `packages/ceo_chatbot_core/` - shared library. Holds `GCSStorage` (the
  Google Cloud Storage sync helper used by every service) and a small YAML
  loader. Anything used by more than one service lives here.
- `services/ceo_ingest_docs/` - the **extract** service. Clones the CEO docs
  repo from GitHub and uploads it to GCS. Installs an `ingest-docs` command.
- `services/ceo_build_index/` - the **pipeline** service. Reads docs from GCS
  (or from a local copy), builds a FAISS index, saves it locally, and uploads
  the index files to GCS. Installs a `build-index` command. Pinned to CPU
  PyTorch so the install stays small.
- `services/ceo_build_index_gpu/` - GPU variant of the pipeline service. Same
  pipeline logic, but pulls `faiss-gpu-cu12` and the CUDA-enabled torch wheel
  instead of their CPU counterparts. Installs a `build-index-gpu` command.
  See [GPU pipeline variant](#gpu-pipeline-variant) below for setup details.
- `services/ceo_rag_chatbot/` - the **chatbot** service. Loads the RAG db, embeds queries, runs retrieval, and sends the question and matching chunks to the chosen LLM. Installs a `chatbot` command. Pinned to CPU PyTorch so the install stays small.
- `services/ceo_inference/` - an optional local LLM server ([Ollama](https://docs.ollama.com/docker)) for running the `local` model on your own GPU. Only a Dockerfile and a start script, not a Python package. See [Local LLM inference server (Ollama)](#local-llm-inference-server-ollama).
- `demo/chainlit/chainlit-demo/` - a Chainlit browser UI that proxies questions to the chatbot's FastAPI server. Instructions for running it are below.

Why this shape: each service declares only the deps it actually needs, so a
Docker image for one service does not pull in the other services' libraries
(no torch-CUDA wheels in the chatbot image, no FastAPI in the pipeline image).
The shared lockfile keeps every service on consistent versions of common
libraries (pydantic, google-cloud-storage, etc.).

# 🗺️ Navigating the repo

```{bash}
ceo-chatbot/
├── .venv/                       # uv virtual environment (created on first `uv sync`)
├── conf/
│   ├── base/                    # shared config tracked in git
│   │   ├── prompts.yml          # chatbot prompt templates
│   │   └── rag_config.yml       # embedding model, LLM choices, GCS paths, GitHub repo
│   └── local/                   # personal/local configs (gitignored)
│
├── data/                        # working copies of docs and FAISS index (not tracked)
│
├── packages/
│   └── ceo_chatbot_core/        # shared library: GCSStorage, yaml utils
│       ├── pyproject.toml
│       └── src/ceo_chatbot_core/
│
├── services/
│   ├── ceo_ingest_docs/         # extract service: GitHub repo → GCS
│   │   ├── Dockerfile
│   │   ├── pyproject.toml
│   │   └── src/ceo_ingest_docs/
│   ├── ceo_build_index/         # pipeline service: docs → FAISS index → GCS
│   │   ├── Dockerfile
│   │   ├── pyproject.toml
│   │   └── src/ceo_build_index/
│   ├── ceo_build_index_gpu/     # GPU variant of pipeline: same logic, CUDA deps
│   │   ├── Dockerfile
│   │   ├── pyproject.toml
│   │   └── src/ceo_build_index_gpu/
│   ├── ceo_rag_chatbot/         # chatbot: FastAPI server + RAG pipeline
│   │   ├── Dockerfile
│   │   ├── pyproject.toml
│   │   └── src/ceo_rag_chatbot/
│   └── ceo_inference/           # optional local LLM server (Ollama)
│       ├── Dockerfile
│       └── entrypoint.sh
│
├── demo/
│   └── chainlit/
│       └── chainlit-demo/       # Chainlit browser UI (talks to the FastAPI chatbot)
├── scripts/                     # ad-hoc helper scripts
├── tests/
│   ├── app/                     # FastAPI route unit tests
│   ├── build_index/             # pipeline unit tests
│   ├── chatbot/                 # chatbot unit tests
│   ├── core/                    # shared-library unit tests
│   ├── ingest/                  # extract unit tests
│   ├── test_storage.py          # GCSStorage.sync_up unit tests
│   ├── test_rag.py              # live RAG smoke test (requires running chatbot)
│   ├── simulate_conversation.py # end-to-end conversation simulation (requires live index)
│   ├── test_ceo_docs_citations.py  # citation quality tests (requires live index)
│   ├── test_collect_earth_scenarios.py  # scenario tests (requires live index)
│   ├── test_utils.py            # shared mock utilities for the above live tests
│   └── vector_db_exists.py      # checks whether the local FAISS index is present
│
├── pyproject.toml               # workspace root (virtual — no installable package)
├── uv.lock                      # single lockfile for the whole workspace
└── README.md
```


# 🚀 Getting Started

## What you'll need

- A computer with Python 3.12 or newer
- A Google Cloud account with access to the project (ask your team lead)
- An API key for the hosted LLM you will use (for example Gemini), or an NVIDIA GPU to run the local model instead (see step 3)
- A HuggingFace access token (the embedding model is gated - see step 5)
- About 15 minutes for first-time setup

Docker is optional - only needed if you want to test the deployed-image
version of the chatbot service on your laptop before pushing to the cloud.

## First-time setup

### 1. Install the Google Cloud command-line tool

This is for authentication for the GCS buckets.

Follow the instructions for your OS here:
https://cloud.google.com/sdk/docs/install

To check it installed correctly:

`gcloud --version`

You should see output starting with "Google Cloud SDK".

### 2. Authenticate with Google Cloud and set your Project ID

Run this in your terminal:

`gcloud auth application-default login`

Sign in with your Google account which has access to the project in the browser window that opens.

> **Important:** the words `application-default` matter. Plain
> `gcloud auth login` only signs the command-line tool in. The
> `application-default` version writes a credentials file that Python
> programs can find. If you skip this you'll get a confusing
> "DefaultCredentialsError" later.

Then tell gcloud which project to use:

`gcloud config set project YOUR-PROJECT-ID`

### 3. Get an API key for the model you will use

The chatbot sends each question to one LLM, picked in step 8. Hosted models need an API key from their provider. Follow your SOP, or get one from the provider's website. Save the value; it goes in `.env` in step 7.

| Model name in `rag_config.yml` | Provider | Variable in `.env` |
|---|---|---|
| `gemini` | Google Gemini (key at https://aistudio.google.com/apikey) | `GEMINI_API_KEY` |
| `deepseek-flash` | DeepSeek | `DEEPSEEK_API_KEY` |
| `anthropic` | Anthropic | `ANTHROPIC_API_KEY` |
| `openai` | OpenAI | `OPENAI_API_KEY` |
| `kimi` | Moonshot (Kimi) | `MOONSHOT_API_KEY` |
| `local` | Ollama on your own GPU | none |

You only need the key for the model you will use. The `local` model needs no key, but it needs an NVIDIA GPU (see [Local LLM inference server (Ollama)](#local-llm-inference-server-ollama)).

### 4. Install `uv`

macOS/Linux
```{bash}
curl -LsSf https://astral.sh/uv/install.sh | sh
```

See the [uv installation docs for Windows installation instructions](https://docs.astral.sh/uv/getting-started/installation/#__tabbed_1_2).

This project uses uv for dependency management. uv is workspace-aware - you
run a single `uv sync` and it installs every workspace member's dependencies
into one shared `.venv/`. [Read more about uv in the docs.](https://docs.astral.sh/uv/getting-started/)

Also see [CONTRIBUTING.md](CONTRIBUTING.md) for more detail on developing with `uv` in this project.

### 5. Get a HuggingFace token (for the embedding model) and authenticate with HuggingFace

The default embedding model - [`google/embeddinggemma-300m`](https://huggingface.co/google/embeddinggemma-300m) - is gated, meaning you have to accept its license before you can download it.

1. Visit the model page above and click **Acknowledge license**. Access is granted instantly.
2. Generate an access token: Profile → Settings → Access Tokens → **+ Create new token** → Token type **Read** → **Create token**. Copy the value.
3. Save the token in your `.env` (see step 7), under `HF_TOKEN=…`.

```{bash}
uv run hf auth login
```

### 6. Install the project

#### 6.1. Clone the repo

SSH:
```{bash}
git clone git@github.com:sig-gis/ceo-chatbot.git
cd ceo-chatbot
```

HTTPS:
```{bash}
git clone https://github.com/sig-gis/ceo-chatbot.git
cd ceo-chatbot
```

#### 6.2. Install all workspace members

Run this from the project root:

```{bash}
uv sync --all-packages
```

This creates `.venv/` and installs every workspace member's dependencies in
one go. The first run takes a couple of minutes (it has to download PyTorch,
sentence-transformers, etc.). Subsequent runs are quick.

You should see something like:

```
Resolved N packages in …
Installed M packages in …
 + ceo-build-index==0.1.0 (from file:///.../services/ceo_build_index)
 + ceo-chatbot-core==0.1.0 (from file:///.../packages/ceo_chatbot_core)
 + ceo-ingest-docs==0.1.0 (from file:///.../services/ceo_ingest_docs)
 + …
```

The three lines starting with `ceo-…` confirm each workspace member was
installed in editable mode.

Alternatively, you can only install dependencies for the specific service you want:

```{bash}
uv sync --package ceo_ingest_docs  # extract service
uv sync --package ceo_build_index  # pipeline service
uv sync --package ceo_rag_chatbot  # chatbot service
```

### 7. Configure your environment

Copy `.env.example` to `.env` and fill in the values:

```bash
cp .env.example .env
```

Open `.env` in any text editor and set each variable. Each line has a comment
explaining what it's for. The values you'll need:

- `GOOGLE_APPLICATION_CREDENTIALS` - path to your ADC file (Linux:
  `~/.config/gcloud/application_default_credentials.json`). Step 2 created it.
- `GOOGLE_CLOUD_PROJECT` - the project you set in step 2.
- `DOCS_BUCKET` and `PREFIX` - where the source docs live in GCS.
- `DB_BUCKET` - where the FAISS index gets uploaded.
- The API key for your model, from step 3 (for example `GEMINI_API_KEY`). Leave the others as they are.
- `HF_TOKEN` - from step 5.

> **Never commit `.env`** and never copy it into Docker images.

### 8. Choose which LLM to use

The chatbot can use any model listed under `llm.models` in `conf/base/rag_config.yml`. The `active_model` setting picks which one. The repo default is `local`. For example, to use Gemini instead:

```yaml
llm:
  active_model: gemini
```

Each entry under `llm.models` sets where the model lives (`base_url`), its name at the provider (`model`), and which `.env` variable holds its key (`api_key_env`). Other optional settings include `temperature`, `timeout` (seconds), `fallback` (backup model names to try if the main one fails), `probe`, and `json_mode`.

`probe: true` (set on `local`) makes the chatbot check the local server every 5 seconds and refuse questions until the model is loaded. See [Local LLM inference server (Ollama)](#local-llm-inference-server-ollama).

`json_mode: true` tells the chatbot the provider supports JSON output mode, which makes the question-interpretation step faster and more reliable. Only set it if the provider's docs say it supports `response_format` `json_object`; some providers (for example Anthropic) reject it.

Why this matters: each model needs its own API key. The `api_key_env` field of the chosen model names the variable in `.env` that must hold the key. Models without `api_key_env` (like `local`) need no key.

If the key is missing, the chatbot stops at startup with an error like:

```
ValueError: DEEPSEEK_API_KEY is not set, but model 'deepseek-flash' needs it
```

## Running on your laptop

Each service is exposed as a command by the workspace:

| Command | What it does | Implemented in |
|---|---|---|
| `uv run ingest-docs` | Clones the CEO docs repo and syncs it to GCS | `services/ceo_ingest_docs` |
| `uv run build-index` | Builds the FAISS index from docs in GCS | `services/ceo_build_index` |
| `uv run --env-file .env chatbot` | Starts the chatbot API at http://localhost:8080 | `services/ceo_rag_chatbot` |

Run them in order - extract first, build-index second, then the chatbot.

> **Chat UI:** once the chatbot is running (on your laptop or in Docker), you
> can also launch the [Chainlit UI](#running-the-chainlit-ui) to talk to it
> from a browser.

### 1. Sync the source docs with GCS

```bash
uv run ingest-docs
```

This clones the CEO documentation repository (configured under `github:` in
`conf/base/rag_config.yml`) into a temp directory and uploads any new or
changed files to the GCS docs bucket.

If it works, you will see a summary line like this at the end (42 is an
arbitrary number):

```
{'uploaded': 42, 'skipped': 0, 'total': 42}
```

`uploaded` is files sent to GCS, `skipped` is files already up to date,
`total` is their sum. The source repo is configured under `github:` in `conf/base/rag_config.yml`.

### 2. Build the search index

```bash
uv run build-index
```

This converts the source docs into a FAISS vector index that the chatbot
searches at query time. It works as follows:

1. **Docs**: downloads the RST source docs from GCS into `data/ceo-docs/`
   (configurable via `docs_path` in `conf/base/rag_config.yml`). Pass
   `--local` / `-l` to skip the download and use whatever is already on disk
   instead — useful when iterating locally without re-fetching files you
   already have.
2. **Index**: loads the docs, splits them into chunks, embeds each chunk
   using the HuggingFace model, and builds a FAISS index. Saves the result to
   `data/vectorstores/ceo_docs_faiss/` (configurable via `vectorstore_path`)
   and uploads it to GCS.

Run this any time you want to rebuild the index - for example, after step 1
has synced new docs.

<!-- #### 3.1. Install dependencies

The pipeline step requires additional packages (PyTorch, LangChain, sentence-transformers, etc.):

```bash
uv sync --package ceo_build_index
```

If you have an NVIDIA GPU and want GPU-accelerated FAISS, use `pipeline-gpu` instead:

```bash
uv sync --package ceo_build_index_gpu
```

> **Note on GPU PyTorch:** `ceo_build_index_gpu` installs GPU-accelerated FAISS, but getting a CUDA-enabled PyTorch requires one extra step after `uv sync`. The command depends on your CUDA driver version - check with `nvidia-smi` (the "CUDA Version" field is the maximum your driver supports). See [pytorch.org/get-started/locally](https://pytorch.org/get-started/locally/) for the selector.
>
> **CUDA 13.0 or newer** - PyTorch ships CUDA-enabled wheels directly to PyPI, so no custom index is needed:
> ```bash
> uv pip install torch
> ```
>
> **CUDA 12.8 or older** - wheels come from PyTorch's own index. Use the `cu` suffix matching your CUDA version (e.g. `cu128` for 12.8, `cu126` for 12.6, `cu118` for 11.8):
> ```bash
> uv pip install torch --index-url https://download.pytorch.org/whl/cu128
> ```
>
> Without this step, `torch.cuda.is_available()` returns `False` even with a GPU present, and `--device auto` selects CPU.

#### 3.2. Run

To build the pipeline, it will run on your CPU by default, but it accepts args for other device types (See below). Run this command to build the index and upload it to GCS. The code block below **includes all commands required so far**

```bash
uv sync --package ceo_build_index # or ceo_build_index_gpu instead
# uv pip install torch --index-url https://download.pytorch.org/whl/cu128
# uv pip install torch # For CUDA >= 13
uv run build-index #--device mps|cpu|cuda  (GPU image: build-index-gpu)
```

If there are local data stores, it will not be resynced. Remove the existing corpus before running the above command. -->

#### Options

**`--local` / `-l` — use local docs instead of downloading from GCS**

| Flag | Behaviour |
|------|-----------|
| *(omitted)* | Default. Always downloads docs from GCS before building. |
| `--local` | Uses the docs already in `data/ceo-docs/`. If that directory is empty, falls back to downloading from GCS and logs a warning. |

Use `--local` when you're iterating on the index locally and the docs haven't changed — it skips the GCS round-trip and goes straight to embedding.

```bash
uv run build-index --local
```

**`--device` — which hardware runs the embedding model (the slow part)**

| Flag | When to use |
|------|-------------|
| `--device auto` | Default. Picks `cuda` if available, then `mps`, then `cpu`. |
| `--device cpu` | Force CPU. Safe on any machine. Slowest. |
| `--device cuda` | Force NVIDIA GPU. Requires CUDA-enabled torch - see the note below. |
| `--device mps` | Force Apple Silicon GPU (M1/M2/M3 Mac). Requires macOS 12.3+. |

Example forcing CPU even on a GPU machine:

```bash
uv run build-index --device cpu
```

> **Note on GPU:** `services/ceo_build_index` pins PyTorch to the CPU wheel
> on PyPI to keep installs small. If you want CUDA acceleration locally, you
> can override the source pin by editing `services/ceo_build_index/pyproject.toml`
> or installing a CUDA wheel into the venv manually:
> ```bash
> uv pip install torch --index-url https://download.pytorch.org/whl/cu128
> ```
> (Replace `cu128` with the CUDA version reported by `nvidia-smi` - see
> [pytorch.org/get-started/locally](https://pytorch.org/get-started/locally/).)
>
> For the chatbot service which only needs to run inference on the embedded
> query and offloads generation to the LLM, CPU is the right default. For
> indexing the ~300 RST docs, CPU runs in 10–30 minutes, GPU in under 5.

#### What to expect

The script logs each phase. You may see warnings about 'reference not found'
(upstream doc cross-refs), translation warnings for missing locale files, and
'no avx2' if FAISS isn't using AVX2-optimized binaries — these are harmless.

Default run (downloads docs from GCS every time):

```
2026-04-30 12:00:01 - INFO - Using device: cpu
2026-04-30 12:00:02 - INFO - Downloaded 312 files from gs://my-docs-bucket/collect-earth-online-doc/docs/source
2026-04-30 12:04:30 - INFO - Index saved to data/vectorstores/ceo_docs_faiss
2026-04-30 12:04:31 - INFO - Index uploaded to gs://my-db-bucket/ceo-docs-faiss/
gs://my-db-bucket/ceo-docs-faiss/
```

With `--local` (skips the GCS download, uses docs already on disk):

```
2026-04-30 12:00:01 - INFO - Using device: cpu
2026-04-30 12:00:01 - INFO - Using local doc store at data/ceo-docs
…
```

The last line printed is the GCS path of the uploaded index. The index is
also kept on disk at `data/vectorstores/ceo_docs_faiss/` (not tracked by
git).

### 3. Run the chatbot

This starts the chatbot API directly on your laptop, without Docker. It is
the quickest way to try a change to the chatbot code.

Before you start, check that `.env` has these values (see
[Configure your environment](#7-configure-your-environment)):

- `GOOGLE_APPLICATION_CREDENTIALS` - the full path to your ADC file, for
  example `/home/yourname/.config/gcloud/application_default_credentials.json`.
- `GOOGLE_CLOUD_PROJECT` and `DB_BUCKET` - the chatbot downloads the index from
  this bucket.
- `HF_TOKEN` - for the embedding model.
- The API key for your `active_model` (not needed for `local`).

From the project root:

```bash
uv run --env-file .env chatbot
```

`--env-file .env` loads `.env` into the environment. This matters because the
Hugging Face library and the LLM key lookup read their values from the
environment, not from the file.

On startup the chatbot downloads the index from GCS into
`data/vectorstores/ceo_docs_faiss/` (replacing any local copy) and loads the
embedding model. When it is ready you should see:

```
INFO:ceo_rag_chatbot.lifespan:chatbot ready in 6.1s
INFO:     Uvicorn running on http://0.0.0.0:8080 (Press CTRL+C to quit)
```

Then follow [Check it is running](#check-it-is-running) and
[Sample query](#sample-query) below; they work the same way. Stop the chatbot
with Ctrl+C.

**Using the `local` model.** Start only the local LLM server in Docker (it
needs an NVIDIA GPU; see
[Local LLM inference server (Ollama)](#local-llm-inference-server-ollama)):

```bash
docker compose up -d inference
```

Naming the `inference` service starts it even though its `local-llm` profile
is not turned on. Then, in `conf/base/rag_config.yml`, set the `local` model's
address to your laptop instead of the Compose service name:

```yaml
    local:
      base_url: http://localhost:11434/v1
```

Change it back to `http://inference:11434/v1` before running the chatbot with
Docker Compose. Stop the server when you are done with
`docker compose stop inference`.

## Running with Docker

Each service has its own Dockerfile under `services/<name>/Dockerfile`.
They are always built from the repo root so the workspace `uv.lock` is in the build context - every image installs only its own workspace member's dependency closure via `uv sync --package <name>`.

### Build the extract image

The extract service (`ceo-ingest-docs`) clones the upstream CEO docs repository and syncs it to GCS. From the project root:

```bash
docker build -f services/ceo_ingest_docs/Dockerfile -t ceo-ingest-docs:latest .
```

The first build takes a minute or two while uv resolves the workspace and installs the few dependencies (`pydantic`, `google-cloud-storage`, `pyyaml`, the shared `ceo_chatbot_core`) along with `git` - needed at runtime because the loader shells out to `git clone`. Subsequent builds reuse cached layers.

When it finishes you should see something like:

```
=> exporting to image
=> => writing image sha256:...
=> => naming to docker.io/library/ceo-ingest-docs:latest
```

Check the final image size:

```bash
docker image ls ceo-ingest-docs:latest
```

### Run the extract container

The container needs the same `.env` you use for local development - specifically `GOOGLE_CLOUD_PROJECT`, `DOCS_BUCKET`, and `PREFIX` - plus access to your Google Cloud credentials so it can write to the bucket.

The easiest way to supply credentials locally is the same pattern used for the chatbot below: bind-mount your ADC file (created by `gcloud auth application-default login`) and point the container at it with `GOOGLE_APPLICATION_CREDENTIALS`.

**Linux / macOS:**

```bash
docker run --rm \
  --env-file .env \
  -v "$HOME/.config/gcloud/application_default_credentials.json:/gcp/adc.json:ro" \
  -e GOOGLE_APPLICATION_CREDENTIALS=/gcp/adc.json \
  ceo-ingest-docs:latest
```

**Windows (PowerShell):**

```powershell
docker run --rm `
  --env-file .env `
  -v "$env:APPDATA\gcloud\application_default_credentials.json:/gcp/adc.json:ro" `
  -e GOOGLE_APPLICATION_CREDENTIALS=/gcp/adc.json `
  ceo-ingest-docs:latest
```

The container clones the upstream docs repo into a temp directory and uploads any new or changed files to your `DOCS_BUCKET`. When it finishes you'll see the same summary line as `uv run ingest-docs`:

```
{'uploaded': 42, 'skipped': 0, 'total': 42}
```

`uploaded` is files sent to GCS, `skipped` is files already up to date,
`total` is their sum.

> **Note on Cloud Run Jobs:** when deploying this image to Cloud Run
> Jobs, you do not use `docker run`. Environment variables are set in
> the job configuration, and the attached service account supplies
> credentials automatically (no ADC bind-mount needed).

### Build the pipeline image

The pipeline service (`ceo-build-index`) reads the source docs from GCS (or a local copy if one exists), splits them into chunks, embeds each chunk with a HuggingFace model, builds a FAISS index, and uploads the index back to GCS. The chatbot service reads from that same path on startup. From the project root:

```bash
docker build -f services/ceo_build_index/Dockerfile -t ceo-build-index:latest .
```

The first build takes several minutes - this image carries the heavyweight machine-learning stack: PyTorch (CPU-only, ~200 MB), sentence-transformers, transformers, faiss-cpu, langchain-*, and `unstructured` (for RST parsing). The pyproject pins torch to the CPU wheel index, so this image never pulls CUDA wheels and stays under the 4 GB target. Subsequent builds reuse cached layers - only the changed layers rebuild.

When it finishes you should see something like:

```
=> exporting to image
=> => writing image sha256:...
=> => naming to docker.io/library/ceo-build-index:latest
```

Check the final image size:

```bash
docker image ls ceo-build-index:latest
```

### Run the pipeline container

The container needs the same `.env` you use for local development - specifically `GOOGLE_CLOUD_PROJECT`, `DOCS_BUCKET`, `DB_BUCKET`, `PREFIX`, and `HF_TOKEN` (the default embedding model is gated; see step 5 of first-time setup if you haven't generated a token yet). It also needs your Google Cloud credentials so it can read from `DOCS_BUCKET` and write to `DB_BUCKET`.

The easiest way to supply credentials locally is the same pattern used for the extract image above: bind-mount your ADC file (created by `gcloud auth application-default login`) and point the container at it with `GOOGLE_APPLICATION_CREDENTIALS`.

**Linux / macOS:**

```bash
docker run --rm \
  --env-file .env \
  -v "$HOME/.config/gcloud/application_default_credentials.json:/gcp/adc.json:ro" \
  -e GOOGLE_APPLICATION_CREDENTIALS=/gcp/adc.json \
  ceo-build-index:latest
```

**Windows (PowerShell):**

```powershell
docker run --rm `
  --env-file .env `
  -v "$env:APPDATA\gcloud\application_default_credentials.json:/gcp/adc.json:ro" `
  -e GOOGLE_APPLICATION_CREDENTIALS=/gcp/adc.json `
  ceo-build-index:latest
```

The default command is `build-index --device cpu`, because this image has no GPU runtime. On CPU the embed step takes about 5-30 minutes for the ~300 RST files in the upstream CEO docs.

You will see log lines like:

```
2026-04-30 12:00:01 - INFO - Using device: cpu
2026-04-30 12:00:01 - INFO - Local docs found at data/ceo-docs, ...
2026-04-30 12:04:30 - INFO - Index saved to data/vectorstores/ceo_docs_faiss
2026-04-30 12:04:31 - INFO - Index uploaded to gs://my-db-bucket/ceo-docs-faiss/
gs://my-db-bucket/ceo-docs-faiss/
```

The last line printed is the GCS path of the uploaded index - this is exactly what `uv run build-index` prints, and the chatbot service reads from this same path on startup.

By default the container is stateless: it has no source docs baked in (the repo's `data/` directory is excluded from the build context via `.dockerignore`), so every run downloads the docs from `DOCS_BUCKET` before chunking. If you are iterating locally and want repeated runs to reuse the same working copy, bind-mount your host `data/` onto `/app/data/`. The pipeline checks `data/ceo-docs/` first and only falls back to GCS when it finds no RST files there:

```bash
docker run --rm \
  --env-file .env \
  -v "$HOME/.config/gcloud/application_default_credentials.json:/gcp/adc.json:ro" \
  -e GOOGLE_APPLICATION_CREDENTIALS=/gcp/adc.json \
  -v "$PWD/data:/app/data" \
  ceo-build-index:latest
```

> **Note on Cloud Run Jobs:** as with the extract image, environment variables are set on the job configuration and the attached service account supplies credentials automatically. `HF_TOKEN` should live in Secret Manager and be referenced from there rather than passed as a plain env var.

If you have downloaded the model locally already, you can bind-mount it to the docker container as well:

```bash
docker run --rm \
  --env-file .env \
  -v "$HOME/.config/gcloud/application_default_credentials.json:/gcp/adc.json:ro" \
  -e GOOGLE_APPLICATION_CREDENTIALS=/gcp/adc.json \
  -v "$PWD/data:/app/data" \
  -v "$HOME/.cache/huggingface:/root/.cache/huggingface" \
  ceo-build-index:latest
```

### GPU pipeline variant

The `ceo-build-index-gpu` service runs the same indexing pipeline as `ceo-build-index`
but uses `faiss-gpu-cu12` and a CUDA-enabled torch wheel. Use it when you have an NVIDIA
GPU and want to cut embedding time down.

> **Docker only.** You cannot run the GPU variant with `uv run build-index-gpu` outside
> of Docker. The repo is one uv workspace with a single `uv.lock`, and because
> `ceo-build-index` pins torch to the CPU wheel index, uv resolves one torch build for
> the whole workspace — so the lockfile always installs CPU torch. Locally that means
> `--device cuda` fails with "Torch not compiled with CUDA enabled". The Docker image
> works around this by reinstalling the CUDA torch build from an explicit PyTorch index
> after `uv sync` (see the `TORCH_CUDA_INDEX` build arg in the Dockerfile).

#### Choosing the CUDA version

The Dockerfile installs the **cu128** torch wheel (CUDA 12.8) by default. To target a different CUDA version, check your driver's maximum CUDA version with `nvidia-smi` (the "CUDA Version" field, top-right), pick the matching index from [pytorch.org/get-started/locally](https://pytorch.org/get-started/locally), and pass it as a build arg — no file edits or `uv lock` needed:

```bash
docker build -f services/ceo_build_index_gpu/Dockerfile \
  --build-arg TORCH_CUDA_INDEX=https://download.pytorch.org/whl/cu126 \
  -t ceo-build-index-gpu:latest .
```

The Dockerfile sets the device to `cuda` by default to enforce GPU usage. Building the image for the first time will take several minutes as there are large libraries to download. Build and run:

```bash
docker build -f services/ceo_build_index_gpu/Dockerfile -t ceo-build-index-gpu:latest .

docker run --rm --device nvidia.com/gpu=all \
  --env-file .env \
  -v "$HOME/.config/gcloud/application_default_credentials.json:/gcp/adc.json:ro" \
  -e GOOGLE_APPLICATION_CREDENTIALS=/gcp/adc.json \
  ceo-build-index-gpu:latest
```

> **GPU access needs the native Docker Engine.** `--device nvidia.com/gpu=all` (or
> `--gpus all`) only works on the native Docker Engine with the NVIDIA Container Toolkit
> installed. If you see some weird problems with missing GPU's or CUDA drivers, it may be because it is not interacting with the native Docker Engine. 
> For example, Docker Desktop on Linux runs its daemon in a VM that cannot see the host
> GPU.

> **Note on Cloud Run Jobs:** GPU-enabled Cloud Run Jobs require a GPU machine type
> in the job configuration. Credentials still come from the attached service account;
> no ADC bind-mount is needed.

### Build the chatbot image

The chatbot service (`ceo-rag-chatbot`) downloads the FAISS index from GCS on startup, loads the embedding model from HuggingFace, and serves a FastAPI app at `/chat`. From the project root:

```bash
docker build -f services/ceo_rag_chatbot/Dockerfile -t ceo-rag-chatbot:latest .
```

The first build takes several minutes - it installs the same heavyweight machine-learning stack as the pipeline image (PyTorch CPU, sentence-transformers, transformers, faiss-cpu, langchain-*) plus FastAPI/uvicorn and the OpenAI Python library, which the chatbot uses to talk to every LLM provider. The pyproject pins torch to the CPU wheel index, so this image never pulls CUDA wheels. Subsequent builds reuse cached layers - only the changed layers rebuild.

When it finishes you should see something like:

```
=> exporting to image
=> => writing image sha256:...
=> => naming to docker.io/library/ceo-rag-chatbot:latest
```

Check the final image size:

```bash
docker image ls ceo-rag-chatbot:latest
```


### Run the chatbot container

The container reads its configuration from your `.env` file - the same one you use for local development. Make sure it contains these keys:

```
GOOGLE_CLOUD_PROJECT=...
DB_BUCKET=...
HF_TOKEN=...
```

plus the API key for your `active_model` (for example `GEMINI_API_KEY=...`; see "Choose which LLM to use"). The `local` model needs no key, but this `docker run` command cannot reach the local LLM server. To use `local` in Docker, use [Docker Compose](#running-with-docker-compose).

It also needs your Google Cloud credentials so it can download the FAISS index from GCS. An earlier step - `gcloud auth application-default login` - creates an ADC file at `~/.config/gcloud/application_default_credentials.json`. Bind-mount this file to `/gcp/adc.json` and point the container at it with `GOOGLE_APPLICATION_CREDENTIALS`.

**Linux / macOS:**

```bash
docker run --rm \
  -p 8080:8080 \
  --env-file .env \
  -v "$HOME/.config/gcloud/application_default_credentials.json:/gcp/adc.json:ro" \
  -e GOOGLE_APPLICATION_CREDENTIALS=/gcp/adc.json \
  ceo-rag-chatbot:latest
```
> **Note on run options**: If you ran the index building pipeline, the document store and embedding model will already exist locally. In that case, there are instructions below to use the existing versions instead of downloading the index and model once more.

**Windows (PowerShell):**

```powershell
docker run --rm `
  -p 8080:8080 `
  --env-file .env `
  -v "$env:APPDATA\gcloud\application_default_credentials.json:/gcp/adc.json:ro" `
  -e GOOGLE_APPLICATION_CREDENTIALS=/gcp/adc.json `
  ceo-rag-chatbot:latest
```

`--env-file` injects every variable from `.env` without exposing secrets in your shell history or in `docker inspect` output. Note that `.env` itself is **not** copied into the image - it's read at runtime from your host.

`-p 8080:8080` publishes the container's port 8080 to your host. Without it, uvicorn listens inside the container but your browser cannot reach it.

The container downloads the FAISS index from GCS (a few seconds) and the embedding model from HuggingFace (the first run fetches roughly 600 MB - 1.2 GB of weights for `google/embeddinggemma-300m`; tqdm progress is silent in `docker logs`). Once ready, you will see:

```
INFO:ceo_rag_chatbot.lifespan:chatbot ready in 6.1s
INFO:     Uvicorn running on http://0.0.0.0:8080 (Press CTRL+C to quit)
```

> **Note on Cloud Deployment:** when deploying to the cloud you do not use `docker run`. Environment variables are set in the service configuration, and secrets (your LLM API key, `HF_TOKEN`) should be stored in GCP Secret Manager/following your SOP and referenced from there rather than passed as plain env vars.

#### Faster local iteration: bind-mounted caches

By default each container is stateless - every run re-downloads the FAISS index from GCS and the embedding model from HuggingFace. For repeated local runs you can bind-mount the host paths the container would otherwise rebuild:

- `$PWD/data:/app/data` - the chatbot writes the FAISS index to `data/vectorstores/ceo_docs_faiss/` inside the container. Mounting the host's `data/` puts that copy on your laptop. The chatbot still downloads the index from GCS on every start and replaces the local copy, so this does not skip the download.
- `$HOME/.cache/huggingface:/root/.cache/huggingface` - the embedding model is cached here. Reusing the host's HuggingFace cache skips the ~600 MB - 1.2 GB model download. If you have already run `uv run build-index` on your host, the model is already there.

**Mount the local `data/` folder only (the index is still downloaded from GCS):**

```bash
docker run --rm \
  -p 8080:8080 \
  --env-file .env \
  -v "$HOME/.config/gcloud/application_default_credentials.json:/gcp/adc.json:ro" \
  -e GOOGLE_APPLICATION_CREDENTIALS=/gcp/adc.json \
  -v "$PWD/data:/app/data" \
  ceo-rag-chatbot:latest
```

**Reuse the HuggingFace model cache only (skip the embedding-model download):**

```bash
docker run --rm \
  -p 8080:8080 \
  --env-file .env \
  -v "$HOME/.config/gcloud/application_default_credentials.json:/gcp/adc.json:ro" \
  -e GOOGLE_APPLICATION_CREDENTIALS=/gcp/adc.json \
  -v "$HOME/.cache/huggingface:/root/.cache/huggingface" \
  ceo-rag-chatbot:latest
```

**Reuse both (fastest cold start):**

```bash
docker run --rm \
  -p 8080:8080 \
  --env-file .env \
  -v "$HOME/.config/gcloud/application_default_credentials.json:/gcp/adc.json:ro" \
  -e GOOGLE_APPLICATION_CREDENTIALS=/gcp/adc.json \
  -v "$PWD/data:/app/data" \
  -v "$HOME/.cache/huggingface:/root/.cache/huggingface" \
  ceo-rag-chatbot:latest
```

These are purely local-dev optimizations - Cloud Run runs fresh containers and always re-downloads from GCS and HuggingFace.

### Check it is running

```bash
curl http://localhost:8080/healthz
```

You should see:

```json
{"status": "ready"}
```

If you see `{"status": "loading"}` with HTTP 503, the index is still
downloading - wait a moment and try again.

With the `local` model, the response also shows the model's state:

```json
{"status":"ready","model_state":"loaded"}
```

Until the state is `loaded`, `/chat` answers with HTTP 503 and a message like
`The local model is not ready yet (state: downloaded). Try again shortly.`
The states, from least to most ready, are `unreachable`, `server_up`,
`downloaded` and `loaded`.

You can also visit http://localhost:8080/docs to see the current API and
schemas.

### Sample query

Ask the RAG system "What is CEO?". Below is a curl request with appropriate
headers hitting the port exposed locally in the `docker run` command.

```{bash}
curl -X 'POST' \
  'http://localhost:8080/chat' \
  -H 'accept: application/json' \
  -H 'Content-Type: application/json' \
  -d '{
  "query": "What is CEO?",
  "history": []
}'
```

Sample response, which returns the answer as well as all cited sources:

```{bash}
{
  "answer": "[CEO](https://collect-earth-online-doc.readthedocs.io/en/latest/index.html) enables users to efficiently collect up-to-date information about their environment and observe changes over time. Users can learn how to [collect data in CEO](https://collect-earth-online-doc.readthedocs.io/en/latest/index.html), [manage an institution](https://collect-earth-online-doc.readthedocs.io/en/latest/index.html), or [create a project](https://collect-earth-online-doc.readthedocs.io/en/latest/index.html). To get started, users can [register for CEO](https://collect-earth-online-doc.readthedocs.io/en/latest/index.html) and set up their Collect Earth Online account.",
  "sources": [
    "https://collect-earth-online-doc.readthedocs.io/en/latest/index.html",
    "https://collect-earth-online-doc.readthedocs.io/en/latest/index.html",
    "https://collect-earth-online-doc.readthedocs.io/en/latest/setup/register.html",
    "https://collect-earth-online-doc.readthedocs.io/en/latest/index.html",
    "https://collect-earth-online-doc.readthedocs.io/en/latest/institution/imagery.html"
  ]
}
```

### Running the Chainlit UI

Once the chatbot container is up and responding at `http://localhost:8080`,
you can launch a browser-based chat interface:

```bash
uv run chainlit run demo/chainlit/chainlit-demo/src/chainlit_demo/demo.py -w
```

The `-w` flag enables auto-reload so Chainlit restarts automatically if you
edit the file.

When Chainlit starts you should see:

```
Your app is available at http://localhost:8000
```

Open that URL in your browser. On first load the UI checks the chatbot's
`/healthz` endpoint to confirm it is ready. If the chatbot is still starting
up, the UI retries every 15 seconds for up to 3 minutes before giving up.

> **Adjusting the timeout:** the per-request timeout (how long the UI waits
> for each `/chat` response) is the `TIMEOUT` constant at the top of
> `demo/chainlit/chainlit-demo/src/chainlit_demo/demo.py`. The default is
> 120 seconds, to leave room for slower local models. Raise it if the chatbot
> is slow to respond on your machine. If the chatbot returns an error (for
> example the local model is not loaded yet), the UI shows the chatbot's message.

### Local LLM inference server (Ollama)

The `local` model in `conf/base/rag_config.yml` runs on your own GPU through [Ollama](https://docs.ollama.com/docker), in its own container (`ceo-inference`). This keeps your questions on your machine and needs no API key. The default model, `llama3.1:8b-instruct-q4_K_M`, fits on a GPU with 8 GB of memory.

**Prerequisite:** an NVIDIA GPU and the NVIDIA Container Toolkit, which lets Docker use the GPU. Follow the install steps in the Ollama Docker docs linked above. On Linux, use the native Docker Engine: Docker Desktop only passes the GPU to containers on Windows (with WSL 2). To check it works:

```bash
docker run --rm --gpus all ubuntu nvidia-smi
```

You should see a table listing your GPU.

The easiest way to run it together with the chatbot is [Docker Compose](#running-with-docker-compose). The steps below run the server on its own, for example to use it with a chatbot started on your laptop.

**Where the chatbot looks for the server.** `models.local.base_url` in `conf/base/rag_config.yml` must match how the chatbot runs:

- Chatbot in Docker Compose (the repo default): `http://inference:11434/v1`. Inside Compose, services reach each other by service name.
- Chatbot on your laptop (outside Docker, see [Run the chatbot](#3-run-the-chatbot)): `http://localhost:11434/v1`.

**Build the image** from the project root:

```bash
docker build -f services/ceo_inference/Dockerfile -t ceo-inference:latest .
```

**Run it:**

```bash
docker run --rm --gpus all \
  -p 11434:11434 \
  -v "$HOME/.ollama:/root/.ollama" \
  -e OLLAMA_MODEL=llama3.1:8b-instruct-q4_K_M \
  ceo-inference:latest
```

- `-v "$HOME/.ollama:/root/.ollama"` stores downloaded models in `~/.ollama` on your machine, so the model is only downloaded once.
- `OLLAMA_MODEL` must match `models.local.model` in `rag_config.yml`. If you change the model, change both.

On the first run the model (about 5 GB) is downloaded. You should see:

```
Model llama3.1:8b-instruct-q4_K_M not in cache, downloading from the Ollama registry
...
Model llama3.1:8b-instruct-q4_K_M loaded into memory
```

On later runs the download is skipped:

```
Model llama3.1:8b-instruct-q4_K_M found in cache, skipping download
```

**Check the model is loaded**, from another terminal:

```bash
curl http://localhost:11434/api/ps
```

You should see JSON that lists `llama3.1:8b-instruct-q4_K_M` under `models`. The model stays loaded until the container stops. Press Ctrl+C (or run `docker stop`) to stop it.

**Port already in use?** If the server fails to start because port 11434 is taken, check what holds it:

```bash
sudo ss -ltnp | grep ':11434'
```

No output means the port is free. Otherwise the last column names the program. A host install of Ollama often holds this port; stop it with `sudo systemctl stop ollama` (and start it again later with `sudo systemctl start ollama`). The same check works for the chatbot's port 8080.

### Running with Docker Compose

`docker-compose.yml` at the repo root wires all the services together so you do not
have to manage `docker run` flags by hand.

Compose builds the same images, with the same names, as the `docker build` commands above
(for example `ceo-rag-chatbot:latest`). The image names do not depend on your folder name.

Every service has a profile. Pass `--profile` to choose what starts:

| Profile | Services it starts |
|---|---|
| `chatbot` | `chatbot` |
| `local-llm` | `chatbot`, `inference` |
| `jobs` | `ingest`, `pipeline` |
| `jobs-gpu` | `ingest`, `pipeline-gpu` |

> **Note on credentials:** `GOOGLE_APPLICATION_CREDENTIALS` in `.env` must be an
> absolute path. Docker Compose does not expand tilde (`~/...`). Use the full path,
> for example `/home/yourname/.config/gcloud/application_default_credentials.json`.

Run the steps in this order.

#### Step 1: Build the index (`jobs` or `jobs-gpu`)

The chatbot downloads the index from GCS when it starts, so build the index first.

**CPU pipeline** (ingest docs, then build the FAISS index):

```bash
docker compose --profile jobs run --rm pipeline
```

The `jobs` profile starts only the one-shot jobs. This command runs the ingest job first and waits for it to
finish. Then it runs the pipeline job and exits with the pipeline's exit code, which is
useful in CI. `--rm` removes the pipeline container when it finishes. The last line printed is the GCS path of the uploaded index.

**GPU pipeline** (same pipeline, CUDA-accelerated):

```bash
docker compose --profile jobs-gpu run --rm pipeline-gpu
```

You should see `Using device: cuda` near the start, and the last line is the GCS path of the uploaded index.

**Run a single job.** `--no-deps` skips the ingest job:

```bash
docker compose --profile jobs run --rm ingest
docker compose --profile jobs run --rm --no-deps pipeline
docker compose --profile jobs-gpu run --rm --no-deps pipeline-gpu
```

#### Step 2: Start the chatbot (`chatbot` or `local-llm`)

**Hosted model** (for example `active_model: gemini`). No GPU is needed:

```bash
docker compose --profile chatbot up
```

**Local model** (needs an NVIDIA GPU; see [Local LLM inference server (Ollama)](#local-llm-inference-server-ollama) for prerequisites). This starts the chatbot and the local LLM server:

```bash
docker compose --profile local-llm up
```

This also starts the `inference` service (the Ollama server). Use it when `active_model` in `conf/base/rag_config.yml` is `local`, the repo default. The first start downloads the model (about 5 GB) into `~/.ollama`. You should see `Model ... loaded into memory` from `inference-1`, then `local model ... state: loaded` from `chatbot-1`. Until then, the chatbot answers questions with a "not ready yet" message. The model name is set by `OLLAMA_MODEL` in `docker-compose.yml` and must match `models.local.model` in `rag_config.yml`.

Both commands build the image if needed. Then check that the chatbot is running (see [Check it is running](#check-it-is-running)):

```bash
curl http://localhost:8080/healthz
```

You should see `{"status":"ready"}`. With the local model, you also see `"model_state":"loaded"`.

#### Step 3: Stop and remove everything

```bash
docker compose --profile '*' down
```

Each container and the network are listed as `Removed`. `--profile '*'` removes the chatbot, job and `inference` containers and the network. Downloaded models stay in `~/.ollama` for next time.

#### Other tasks

**What happens if the local model stops.** The chatbot checks the inference server every 5 seconds. To see this, stop the server in another terminal:

```bash
docker compose stop inference
```

After about 5 seconds, questions get this answer (HTTP 503), and the Chainlit UI shows the same message:

```json
{"detail":"The local model is not ready yet (state: unreachable). Try again shortly."}
```

Start the server again:

```bash
docker compose --profile local-llm start inference
```

The chatbot logs the state changing back to `loaded`, and questions work again without restarting the chatbot.

**Switch models without rebuilding.** `conf/` is mounted into the chatbot container, so edit `active_model` in `conf/base/rag_config.yml` and restart only the chatbot:

```bash
docker compose restart chatbot
```

Why this matters: the chatbot reads the config once at startup, so a restart is needed, but no image rebuild. The chatbot logs `chatbot ready in ...s` again. With a hosted model, `curl http://localhost:8080/healthz` shows `{"status":"ready"}` with no `model_state`, because only the local model is checked. If you switch to `local`, start the inference server first with `docker compose --profile local-llm up -d inference`. To free the GPU after switching away from `local`, run `docker compose stop inference`.

**Rebuild images after code changes:**

```bash
docker compose --profile '*' build
docker compose --profile chatbot up --build
```

`--profile '*'` builds all images, including the job images and `inference`.

### Common errors

**`DefaultCredentialsError` in container logs**

The container cannot find Google Cloud credentials. Make sure you included
the `-v` and `-e GOOGLE_APPLICATION_CREDENTIALS` flags shown above. On Linux
the ADC file is at `~/.config/gcloud/application_default_credentials.json`;
on macOS it may be at the same path or under `~/Library/Application Support`.
Run `gcloud auth application-default login` on your laptop first if the file
does not exist.

**`403 Forbidden` when downloading the index**

Your credentials are valid but the service account or user does not have
read access to the GCS bucket. Ask your team lead to grant the
**Storage Object Viewer** role on the bucket.

**`/healthz` returns 503 indefinitely**

The lifespan failed to finish. Check the container logs with
`docker logs <container-id>` for the underlying error (usually a credentials
or bucket-name problem).

**`google-api-core ConnectionError`**

Your machine can't reach Google Cloud. Check your internet connection, VPN,
or firewall.

## Tests

Run all tests with:

```bash
uv run pytest
```

This command also runs two live scenario files that need a reachable LLM
(`test_ceo_docs_citations.py` and `test_collect_earth_scenarios.py`). They fail
without one. To run only the unit tests, use:

```bash
uv run pytest tests/app tests/chatbot tests/core tests/ingest tests/build_index tests/test_storage.py
```

You should see all unit tests pass with no errors. No GCS credentials, model
downloads, or internet connection are required. All external services are
replaced with fakes.

The files at the root of `tests/` (`test_rag.py`, `simulate_conversation.py`,
`test_ceo_docs_citations.py`, `test_collect_earth_scenarios.py`,
`vector_db_exists.py`) are **live scripts**. They need a running chatbot, a
local FAISS index, or a reachable LLM. To run a scenario file against the
local model, start the `inference` service and set `models.local.base_url` to
`http://localhost:11434/v1`. Then run:

```bash
uv run pytest tests/test_collect_earth_scenarios.py
```

### What is covered

| Area | What the tests check |
|---|---|
| **GCS sync logic** (`test_storage.py`) | The four upload/skip decisions in `sync_up`: blob missing, local newer with size change, local newer but same size (touched), remote newer. |
| **GCS storage methods** (`core/`) | `upload`, `download`, `download_prefix`, `blob_updated`, `exists`, and `list` — including that `download` creates missing parent directories and that `download_prefix` strips the remote prefix from local paths. |
| **YAML loader** (`core/`) | Valid files, empty files, missing files, and string vs Path arguments. |
| **Ingestion config** (`ingest/`) | HTTPS URL validation (SSH-style URLs are rejected before any subprocess call), YAML field mapping, and default values for `ref` and `path`. |
| **GitHub loader** (`ingest/`) | Git command construction, repo name parsing from URL, sub-path extraction, error handling for a failed `git clone`, and `FileNotFoundError` when the configured sub-path is missing. |
| **Build index config** (`build_index/`) | `chunk_size` must be positive (a zero value would silently produce an empty index); YAML field mapping for the `embeddings:` section. |
| **RST loader URLs** (`build_index/`) | The two URL-building branches: paths under a `source/` directory (segment stripped) vs. paths without one (relative path used); `.rst` → `.html` conversion; all elements from one file share the same URL. |
| **Device resolution** (`build_index/`) | `--device auto` falls through `cuda → mps → cpu` in the correct priority order; explicit device values are returned unchanged. |
| **API schemas** (`chatbot/`) | `ChatMessage` role allowlist, `ChatRequest` history default, `ChatResponse` fields, and `HealthResponse` status allowlist. |
| **FAISS retriever** (`chatbot/`) | `get_retriever()` forwards `query` and `k` correctly to `similarity_search`, and defaults `k` to 5. |
| **Interpretation model** (`chatbot/`) | Cross-field rules: `search_query` is required when `needs_retrieval=True` and must be `None` otherwise; `context_used` pattern; confidence score bounds. |
| **FastAPI routes** (`app/`) | `/healthz` returns 200/503 based on startup state and reports `model_state` for the local model; `/chat` readiness gate (including 503 until the local model is loaded), happy path, history forwarding, empty sources, missing URL fallback, and schema validation (422 responses). |
| **LLM config** (`chatbot/`) | `active_model` must name a configured model; fallback models reuse the main entry's `base_url` and key; a missing API key error names the variable; the keyless `local` model needs no key; the repo's `rag_config.yml` loads. |
| **OpenAI-compatible provider** (`chatbot/`) | Returns the answer, falls back to the next model on failure, raises the last error when all fail, streams chunks in order, sends JSON mode only when `json_mode` is set, and sends a string prompt as one user message or a message list as given. |
| **Local model probe** (`chatbot/`) | Reports `unreachable`, `server_up`, `downloaded` or `loaded` from the Ollama server's answers, and matches the model name exactly. |
| **Chat messages** (`chatbot/`) | Prompts keep system, user and assistant turns as separate messages, and token counting adds up each message's text. |
