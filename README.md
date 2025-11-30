# Bouldering Video Auto-Clipper

Automatically detect and clip climbing segments from your bouldering videos using AI pose detection.

## Features

- 🤖 **AI-Powered Detection**: Uses MediaPipe pose estimation to detect when someone is climbing
- ✂️ **Automatic Clipping**: Creates video clips automatically based on detected climbing segments
- 🎯 **Smart Segmentation**: Identifies continuous climbing segments with intelligent start/end detection
- ⚡ **Fast Processing**: Configurable frame sampling for efficient processing
- 📊 **Segment Export**: Optional JSON export of detected segments

## Requirements

- Python 3.8+
- ffmpeg (must be installed and available in PATH)

## Quick Setup

### Option 1: Automated Setup (Recommended)

Run the setup script:
```bash
chmod +x setup.sh
./setup.sh
```

This will create a virtual environment and install all dependencies.

### Option 2: Manual Setup

1. Create a virtual environment:
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```

2. Install Python dependencies:
   ```bash
   pip install -r requirements.txt
   ```

### Install ffmpeg

**macOS:**
```bash
brew install ffmpeg
```

**Linux (Ubuntu/Debian):**
```bash
sudo apt-get update
sudo apt-get install ffmpeg
```

**Windows:**
Download from [ffmpeg.org](https://ffmpeg.org/download.html) or use:
```bash
choco install ffmpeg
```

## Usage

**Important:** Make sure to activate the virtual environment first:
```bash
source venv/bin/activate
```

### Basic Usage

Process a single video:
```bash
python video_clipper.py input/DJI_20251113190948_0001_D.MP4
```

Process all videos in a directory:
```bash
python video_clipper.py input/
```

### Advanced Options

```bash
python video_clipper.py input/ \
  --output clips/ \
  --sample-rate 3 \
  --min-confidence 0.6 \
  --save-segments \
  --dry-run
```

**Options:**
- `-o, --output`: Output directory for clips (default: `output`)
- `--sample-rate`: Process every Nth frame (higher = faster, default: 10)
- `--min-confidence`: Minimum pose detection confidence (default: 0.5)
- `--model-complexity`: 0=fastest, 1=balanced (default), 2=most accurate
- `--max-width`: Resize frames to this width for faster processing (0 = no resize, default: 640)
- `--save-segments`: Save detected segments to JSON files
- `--dry-run`: Only detect segments, don't create clips
- `--streaming`: Cut segments immediately as they're detected (faster feedback, no waiting)

**Speed Tips:**
- Increase `--sample-rate` to 20-30 for very long videos (less accurate but much faster)
- Use `--model-complexity 0` for fastest processing (slightly less accurate)
- Increase `--max-width` to 1280 or set to 0 for better accuracy (slower)

**Apple Silicon (M1/M2/M3) Optimizations:**
- MediaPipe automatically uses optimized code paths on Apple Silicon
- Leverages Neural Engine and GPU through Metal Performance Shaders
- Already enabled by default - no additional setup needed!
- Use `--no-gpu` only if you want to disable optimizations

**NVIDIA GPU Acceleration (Linux/Windows):**
- **Yes, NVIDIA GPUs can be significantly faster!** 
  - Typically **3-10x faster** than CPU processing
  - Can process videos in real-time or faster
  - Especially beneficial for high-resolution videos
- However, the standard MediaPipe pip package may not include GPU support
- To enable GPU acceleration on NVIDIA systems:
  1. **Option 1**: Build MediaPipe from source with GPU support (complex, requires CUDA)
  2. **Option 2**: Use a pre-built GPU-enabled MediaPipe package if available
  3. **Option 3**: Use CPU mode (still fast, but slower than GPU)
- The script will automatically detect NVIDIA GPUs and show status
- GPU acceleration requires:
  - NVIDIA GPU with CUDA support
  - CUDA toolkit installed
  - Proper NVIDIA drivers
  - MediaPipe built with GPU support

**Performance Comparison (approximate):**
- **NVIDIA GPU (RTX 3060+):** ~10-30 FPS processing (very fast)
- **Apple Silicon (M1/M2/M3):** ~5-15 FPS processing (fast, optimized)
- **Modern CPU (Intel/AMD):** ~2-5 FPS processing (moderate)
- *Note: Actual speeds depend on video resolution, sample rate, and model complexity*

### Example Workflow

**Standard mode:**
1. Place your videos in the `input/` directory
2. Run the script:
   ```bash
   python video_clipper.py input/ --save-segments
   ```
3. Find your clips in the `output/` directory
4. Review the `*_segments.json` files to see detected segments

**Streaming mode (recommended for long videos):**
```bash
python video_clipper.py input/ --streaming
```
This will cut segments as they're detected, giving you immediate feedback!

## How It Works

**Two Modes:**

### Default Mode (Two-Phase):
1. **Detection Phase** (slower): 
   - Processes entire video to detect climbing segments
   - Uses MediaPipe pose estimation on sampled frames
   - Calculates activity scores based on body position
   - Identifies continuous climbing segments
   - Shows progress during this phase

2. **Cutting Phase** (fast):
   - After detection completes, uses ffmpeg to extract segments
   - No re-encoding (fast copy mode)
   - Creates individual clip files

### Streaming Mode (`--streaming` flag):
- **Single-Phase Process**:
  - Processes video frame-by-frame
  - Cuts segments **immediately** as they're detected
  - Provides faster feedback - you see clips being created in real-time
  - No need to wait for entire video analysis to complete
  - Recommended for long videos where you want to see results as they come

**Detection Details:**
- Uses MediaPipe to detect human poses in video frames
- Calculates climbing activity based on:
  - Vertical body spread (reaching up)
  - Horizontal arm spread (reaching for holds)
  - Pose presence and movement
- Identifies continuous segments where climbing is happening

## Tuning Detection

If the detection isn't working well for your videos, you can adjust:

- **`--min-confidence`**: Lower (0.3-0.4) if poses aren't detected, higher (0.6-0.7) if too many false positives
- **`--sample-rate`**: Increase (3-5) for faster processing, decrease (1) for more accuracy
- Edit `video_clipper.py` to adjust:
  - `activity_threshold` (line ~120): Minimum activity score to consider climbing
  - `min_segment_duration` (line ~121): Minimum clip length
  - `padding_before`/`padding_after` (lines ~122-123): Extra seconds before/after detected segments

## Output

- **Video Clips**: `output/video_name_clip_001.mp4`, `output/video_name_clip_002.mp4`, etc.
- **Segment Data** (if `--save-segments`): `output/video_name_segments.json`

## Troubleshooting

**No segments detected:**
- Check that poses are visible in the video
- Lower `--min-confidence` value
- Ensure good lighting and clear view of the climber

**Too many false positives:**
- Increase `--min-confidence` value
- Adjust `activity_threshold` in the code

**ffmpeg errors:**
- Ensure ffmpeg is installed and in your PATH
- Check video file format is supported

## License

MIT

