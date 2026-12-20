#!/usr/bin/env bash
set -e

case "$(uname -s)" in
    Linux*)
        if ! command -v apt-get >/dev/null 2>&1; then
            echo "Install FFmpeg, Python 3.11+, python3-venv, and python3-pip before continuing." >&2
            exit 1
        fi
        if [ "$(id -u)" -eq 0 ]; then
            apt-get update && apt-get install -y ffmpeg python3 python3-venv python3-pip
        elif command -v sudo >/dev/null 2>&1; then
            sudo apt-get update && sudo apt-get install -y ffmpeg python3 python3-venv python3-pip
        else
            echo "Install FFmpeg, Python 3.11+, python3-venv, and python3-pip with administrator privileges." >&2
            exit 1
        fi
        ;;
    Darwin*)
        if ! command -v brew >/dev/null 2>&1; then
            echo "Install Homebrew, then rerun this script." >&2
            exit 1
        fi
        brew install ffmpeg python
        ;;
    *)
        echo "Unsupported operating system. Install FFmpeg and Python 3.11+ manually." >&2
        exit 1
        ;;
esac

if ! python3 -c 'import sys; sys.exit(sys.version_info < (3, 11))'; then
    echo "Python 3.11 or newer is required." >&2
    exit 1
fi

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --require-hashes -r requirements.txt
mkdir -p output
[ -f .env ] || cp .env.example .env
echo "dataviz-studio setup complete!"
