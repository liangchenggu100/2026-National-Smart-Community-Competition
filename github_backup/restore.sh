#!/bin/bash
set -euo pipefail
if [ "$#" -ne 2 ]; then
    echo 'Usage: bash github_backup/restore.sh NEW_DIRECTORY /path/to/restore.key' >&2
    exit 2
fi
source_dir=$(cd "$(dirname "$0")/.." && pwd -P)
destination=$(realpath -m -- "$1")
key=$(realpath -e -- "$2")
case "$destination/" in "$source_dir/"*) echo 'Choose a new directory outside the checkout.' >&2; exit 2;; esac
umask 077
mkdir -- "$destination"
cd "$source_dir"
rsync -a --exclude='/.git' --exclude='/github_backup' ./ "$destination/"
cat github_backup/Tiny1c.rar.part* > "$destination/vision_training/legacy/Tiny1c.rar"
cat github_backup/snapshot.tar.gz.part* > "$destination/people_training/checkpoints/20261114_174109/snapshot.tar.gz"
gpg --batch --pinentry-mode loopback --passphrase-file "$key" --decrypt github_backup/originals.tar.gz.gpg | tar -xzp -C "$destination"
cd "$destination"
sha256sum -c --quiet "$source_dir/github_backup/files.sha256"
printf 'Restored and verified: %s\n' "$destination"
