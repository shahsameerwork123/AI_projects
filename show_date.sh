#!/usr/bin/env bash
# Display today's date and append it to a file in this project folder.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUTPUT_FILE="$SCRIPT_DIR/today_date.txt"

TODAY="$(date '+%A, %d %B %Y')"

echo "Today's date: $TODAY"
echo "$TODAY" >> "$OUTPUT_FILE"
echo "Saved to: $OUTPUT_FILE"
