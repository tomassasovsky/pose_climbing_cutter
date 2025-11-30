#!/bin/bash

# Script to join all videos in the input folder using ffmpeg

INPUT_DIR="input"
OUTPUT_FILE="output/joined_video.mp4"
CONCAT_LIST=$(mktemp)

# Create output directory if it doesn't exist
mkdir -p output

# Check if ffmpeg is installed
if ! command -v ffmpeg &> /dev/null; then
    echo "Error: ffmpeg is not installed. Please install it first."
    exit 1
fi

# Find all video files in the input directory and sort them
# This will match common video formats: mp4, avi, mov, mkv, etc.
VIDEO_FILES=$(find "$INPUT_DIR" -type f \( -iname "*.mp4" -o -iname "*.avi" -o -iname "*.mov" -o -iname "*.mkv" -o -iname "*.flv" -o -iname "*.wmv" \) | sort)

# Check if any video files were found
if [ -z "$VIDEO_FILES" ]; then
    echo "Error: No video files found in $INPUT_DIR"
    exit 1
fi

echo "Found video files:"
echo "$VIDEO_FILES"
echo ""

# Create the concat file list for ffmpeg
# Format: file 'path/to/video.mp4'
while IFS= read -r video; do
    # Get absolute path to handle spaces and special characters
    abs_path=$(cd "$(dirname "$video")" && pwd)/$(basename "$video")
    echo "file '$abs_path'" >> "$CONCAT_LIST"
done <<< "$VIDEO_FILES"

echo "Concatenating videos..."
echo ""

# Use ffmpeg concat demuxer to join videos
ffmpeg -f concat -safe 0 -i "$CONCAT_LIST" -c copy "$OUTPUT_FILE"

# Check if ffmpeg succeeded
if [ $? -eq 0 ]; then
    echo ""
    echo "Success! Joined video saved to: $OUTPUT_FILE"
else
    echo ""
    echo "Error: Failed to join videos"
    rm -f "$CONCAT_LIST"
    exit 1
fi

# Clean up temporary file
rm -f "$CONCAT_LIST"

echo "Done!"




