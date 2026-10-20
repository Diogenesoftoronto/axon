set dotenv-load := true

default:
    @just --list

# -------------------------------
# Rust development
# -------------------------------

# Build debug binary
build:
    cargo build

# Build optimized release binary
release:
    cargo build --release

# Run Rust tests
test:
    cargo test --all-targets --all-features

# Format Rust code
fmt:
    cargo fmt --all

# Check formatting without modifying files
fmt-check:
    cargo fmt --all -- --check

# Run clippy with warnings denied
clippy:
    cargo clippy --all-targets --all-features -- -D warnings

# Run the full local quality gate
check: fmt-check test clippy release

# Remove build artifacts
clean:
    cargo clean

# Run the Altum CLI; pass args after `--`, e.g. `just run -- --help`
run *args:
    cargo run -- {{args}}

# -------------------------------
# Benchmarks and analysis
# -------------------------------

# Quick single-model benchmark on mode_profile_targeted (requires SYNTHETIC_API_KEY)
bench-quick:
    env PYTHONUNBUFFERED=1 python3 scripts/benchmark_altum.py \
      --base-url "${BASE_URL:-https://api.synthetic.new/openai/v1/}" \
      --dataset benchmarks/mode_profile_targeted.json \
      --model "${MODEL:-hf:MiniMaxAI/MiniMax-M2.5}" \
      --pricing-from-models-api \
      --timeout "${TIMEOUT_S:-120}"

# Research-grade benchmark run on mode_profile_targeted (requires SYNTHETIC_API_KEY)
bench:
    env PYTHONUNBUFFERED=1 python3 scripts/benchmark_altum.py \
      --base-url "${BASE_URL:-https://api.synthetic.new/openai/v1/}" \
      --dataset benchmarks/mode_profile_targeted.json \
      --runs "${RUNS:-3}" \
      --attempts-per-run "${ATTEMPTS_PER_RUN:-3}" \
      --timeout "${TIMEOUT_S:-600}"

# Run all HuggingFace benchmark suites (requires SYNTHETIC_API_KEY)
bench-hf:
    scripts/run_hf_benchmarks.sh

# Run the full multi-suite benchmark wrapper (requires SYNTHETIC_API_KEY)
bench-overall:
    scripts/run_overall_tests.sh

# Regenerate benchmark findings plots
plots:
    python3 scripts/plot_benchmark_findings.py

# Run Bayesian benchmark analysis; pass args after `--`
analyze *args:
    python3 scripts/analyze_bayesian.py {{args}}

# Optimize prompt policy from benchmark outputs; pass args after `--`
optimize-policy *args:
    python3 scripts/optimize_prompt_policy.py {{args}}

# -------------------------------
# Notebooks, docs, paper
# -------------------------------

# Open the marimo benchmark workflow notebook
notebook:
    marimo edit notebooks/benchmark_run_workflow.py

# Serve the static documentation website on http://localhost:8080
docs:
    cd website && python3 -m http.server 8080

# Serve the static documentation website on a custom port, e.g. `just docs-port 9000`
docs-port port="8080":
    cd website && python3 -m http.server {{port}}

# Build the LaTeX paper PDF
paper:
    cd paper && latexmk -pdf main.tex

# Remove LaTeX build artifacts
paper-clean:
    cd paper && latexmk -C main.tex

# -------------------------------
# devenv helpers
# -------------------------------

# Enter the devenv shell
shell:
    devenv shell

# Run the devenv docs process
up:
    devenv up

# Refresh devenv dependencies/lock state
devenv-update:
    devenv update
