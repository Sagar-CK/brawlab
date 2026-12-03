#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
swift build -c release --product brawl-mac
swift build -c release --product BrawlOCR
mkdir -p bin
cp .build/release/brawl-mac bin/brawl-mac
cp .build/release/BrawlOCR bin/brawl-ocr
codesign --force --sign - --identifier brawllab.mac bin/brawl-mac
echo 'Built bin/brawl-mac. Run bin/brawl-mac doctor.'
echo 'Built bin/brawl-ocr. Usage: bin/brawl-ocr EVENTS.jsonl NEW_OCR.jsonl'
