#!/bin/bash
# Setup script for bouldering video clipper

set -e

echo "Setting up bouldering video clipper..."
echo ""

# Find compatible Python version (MediaPipe supports 3.8-3.11)
PYTHON_CMD=""
for version in python3.11 python3.10 python3.9 python3.8 python3; do
    if command -v $version &> /dev/null; then
        PYTHON_VERSION=$($version --version 2>&1 | grep -oE '[0-9]+\.[0-9]+' | head -1)
        MAJOR=$(echo $PYTHON_VERSION | cut -d. -f1)
        MINOR=$(echo $PYTHON_VERSION | cut -d. -f2)
        
        # Check if version is 3.8-3.11 (MediaPipe compatible)
        if [ "$MAJOR" -eq 3 ] && [ "$MINOR" -ge 8 ] && [ "$MINOR" -le 11 ]; then
            PYTHON_CMD=$version
            echo "Found compatible Python: $version ($PYTHON_VERSION)"
            break
        fi
    fi
done

if [ -z "$PYTHON_CMD" ]; then
    echo "Error: No compatible Python version found (3.8-3.11 required for MediaPipe)"
    echo "Please install Python 3.11: brew install python@3.11"
    exit 1
fi

# Check if ffmpeg is installed
if ! command -v ffmpeg &> /dev/null; then
    echo "Warning: ffmpeg is not installed"
    echo "Please install it with: brew install ffmpeg"
    echo ""
fi

# Remove old venv if it exists
if [ -d "venv" ]; then
    echo "Removing existing virtual environment..."
    rm -rf venv
fi

# Create virtual environment
echo "Creating virtual environment with $PYTHON_CMD..."
$PYTHON_CMD -m venv venv

# Activate virtual environment
echo "Activating virtual environment..."
source venv/bin/activate

# Upgrade pip
echo "Upgrading pip..."
pip install --upgrade pip

# Install dependencies
echo "Installing dependencies..."
pip install -r requirements.txt

echo ""
echo "✓ Setup complete!"
echo ""
echo "To use the script, activate the virtual environment first:"
echo "  source venv/bin/activate"
echo ""
echo "Then run:"
echo "  python video_clipper.py input/"
echo ""

