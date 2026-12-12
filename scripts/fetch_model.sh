#!/bin/zsh
# Download an mlx-community model with resumable curl. Usage: ./fetch_model.sh mlx-community/Qwen3-8B-4bit
set -e
repo=$1; dir="models/${repo#*/}"; mkdir -p "$dir"
files=$(curl -s "https://huggingface.co/api/models/$repo" | python3 -I -c "import sys,json;print('\n'.join(s['rfilename'] for s in json.load(sys.stdin)['siblings']))")
for f in ${(f)files}; do
  curl -sSL --retry 5 -C - -o "$dir/$f" "https://huggingface.co/$repo/resolve/main/$f"
  echo "done $f"
done
echo "ALL DONE $dir"
