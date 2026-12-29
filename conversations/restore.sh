#!/bin/bash
set -euo pipefail
if [ "$#" -ne 2 ]; then
    echo 'Usage: bash conversations/restore.sh NEW_DIRECTORY /path/to/restore.key' >&2
    exit 2
fi
umask 077
folder=$(cd "$(dirname "$0")" && pwd -P)
output=$(realpath -m -- "$1")
key=$(realpath -e -- "$2")
case "$output/" in "$(dirname "$folder")/"*) echo 'Choose a new path outside the repository.' >&2; exit 2;; esac
test -s "$key"
mkdir -- "$output"
for product in Codex Claude; do
    mkdir -- "$output/$product"
    for file in "$folder/$product/"*.html.gpg; do
        name=$(basename "$file" .gpg)
        gpg --batch --quiet --pinentry-mode loopback --passphrase-file "$key" --output "$output/$product/$name" --decrypt "$file"
    done
done
cp -- "$folder/index.html" "$output/index.html"
printf 'Open: %s/index.html\n' "$output"
