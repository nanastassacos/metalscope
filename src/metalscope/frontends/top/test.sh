#!/bin/bash
# Node tests for top's pure logic: type-check, bundle each test/*.test.ts with esbuild, then `node --test`.
#   npm install          (once: pi-tui, esbuild and typescript)
#   ./test.sh            (or: npm test)
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
if [ ! -x "$here/node_modules/.bin/esbuild" ] || [ ! -x "$here/node_modules/.bin/tsc" ]; then
	echo "no esbuild or tsc: run \`cd src/metalscope/frontends/top && npm install\`" >&2
	exit 1
fi
out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT
(cd "$here" && node_modules/.bin/tsc -p tsconfig.json) || { echo "type-check failed" >&2; exit 1; }
for t in "$here"/test/*.test.ts; do
	"$here/node_modules/.bin/esbuild" "$t" --bundle --platform=node --format=esm --log-level=warning \
		'--banner:js=import { createRequire as __cr } from "node:module"; const require = __cr(import.meta.url);' \
		--outfile="$out/$(basename "${t%.ts}").mjs"
done
# A home of their own: server.ts reads oMLX's settings (its key) under it.
HOME="$out" node --test "$out"/*.test.mjs
