{ pkgs, lib, config, ... }:

# Altum dev environment. See https://devenv.sh
#
# Provides the full toolchain needed to build the Rust RLM engine, run the
# Python benchmark/analysis scripts, and serve the documentation website.
#   $ devenv shell     # enter the environment
#   $ just             # list available commands
{
  # ---------------------------------------------------------------------------
  # Languages
  # ---------------------------------------------------------------------------

  # Rust: the Altum engine (see Cargo.toml, rust-version = 1.95).
  languages.rust = {
    enable = true;
    channel = "stable";
    components = [ "rustc" "cargo" "clippy" "rustfmt" "rust-analyzer" ];
  };

  # Python: benchmark harness, dataset adapters, and analysis notebooks.
  languages.python = {
    enable = true;
    venv.enable = true;
    venv.requirements = ''
      pandas
      matplotlib
      marimo
    '';
  };

  # ---------------------------------------------------------------------------
  # Extra packages / native build deps
  # ---------------------------------------------------------------------------
  packages = with pkgs; [
    just                     # task runner (see ./justfile)
    gh                       # release downloads / CI helpers
    git

    # Native deps for cargo builds (ouros, reqwest, optional s3 feature).
    pkg-config
    openssl
    cmake

    # LaTeX toolchain for building the paper (paper/main.tex).
    texlive.combined.scheme-medium
  ];

  # ---------------------------------------------------------------------------
  # Environment variables
  # ---------------------------------------------------------------------------
  env = {
    # Default LLM provider endpoint used by the benchmark scripts.
    BASE_URL = lib.mkDefault "https://api.synthetic.new/openai/v1/";
    # Benchmarks read the API key from this env var (SYNTHETIC_API_KEY).
    API_KEY_ENV = lib.mkDefault "SYNTHETIC_API_KEY";
  };

  # ---------------------------------------------------------------------------
  # Convenience scripts (also available as `just` recipes)
  # ---------------------------------------------------------------------------
  scripts.docs.exec = ''
    cd "$DEVENV_ROOT/website" && exec python3 -m http.server "''${1:-8080}"
  '';

  # Long-running docs server, launch with: `devenv up`
  processes.docs.exec = "cd \"$DEVENV_ROOT/website\" && python3 -m http.server 8080";

  enterShell = ''
    echo "Altum dev environment ready."
    echo "  rust:   $(rustc --version 2>/dev/null)"
    echo "  python: $(python3 --version 2>/dev/null)"
    echo "Run 'just' to list available commands."
  '';
}
