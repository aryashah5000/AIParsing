#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "Usage: $0 /path/to/CIHP-.../CIHP" >&2
  exit 2
fi

source_dir="$(cd "$1" && pwd)"
project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
target_dir="${project_root}/datasets/CIHP"

for required in train_img train_parsing train_seg val_img val_parsing val_seg CIHP_train.json CIHP_val.json; do
  if [[ ! -e "${source_dir}/images/${required}" && ! -e "${source_dir}/${required}" ]]; then
    echo "Missing CIHP entry: ${required}" >&2
    exit 1
  fi
done

mkdir -p "${target_dir}/annotations"
link_entry() {
  local source="$1"
  local target="$2"
  if [[ -e "$target" || -L "$target" ]]; then
    if [[ "$(readlink -f "$target")" != "$(readlink -f "$source")" ]]; then
      echo "Refusing to replace existing path: ${target}" >&2
      exit 1
    fi
    return
  fi
  ln -s "$source" "$target"
}

for split in train val; do
  link_entry "${source_dir}/images/${split}_img" "${target_dir}/${split}_img"
  link_entry "${source_dir}/images/${split}_parsing" "${target_dir}/${split}_parsing"
  link_entry "${source_dir}/images/${split}_seg" "${target_dir}/${split}_seg"
  link_entry "${source_dir}/CIHP_${split}.json" "${target_dir}/annotations/CIHP_${split}.json"
done

if [[ -e "${source_dir}/images/test_img" ]]; then
  link_entry "${source_dir}/images/test_img" "${target_dir}/test_img"
fi
if [[ -e "${source_dir}/CIHP_test.json" ]]; then
  link_entry "${source_dir}/CIHP_test.json" "${target_dir}/annotations/CIHP_test.json"
fi

echo "CIHP is available at ${target_dir}"
