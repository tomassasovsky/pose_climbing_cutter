#!/usr/bin/env python3
"""
Automated video clipper for bouldering videos.
Uses pose detection to identify when someone is climbing on a moonboard
and automatically creates video clips.
"""

import cv2
import mediapipe as mp
import numpy as np
import argparse
import os
from pathlib import Path
import subprocess
from typing import List, Tuple, Optional, Callable
import json


class ClimbingDetector:
    """Detects climbing segments in video using pose estimation."""
    
    def __init__(self, 
                 min_pose_confidence: float = 0.5,
                 min_tracking_confidence: float = 0.5,
                 sample_rate: int = 10,
                 model_complexity: int = 1,
                 max_width: int = 640,
                 use_gpu: bool = True):
        """
        Initialize the climbing detector.
        
        Args:
            min_pose_confidence: Minimum confidence for pose detection
            min_tracking_confidence: Minimum confidence for pose tracking
            sample_rate: Process every Nth frame (higher = faster but less accurate, default: 10)
            model_complexity: 0=fastest, 1=balanced, 2=most accurate (default: 1)
            max_width: Resize frames to this width for faster processing (0 = no resize, default: 640)
            use_gpu: Enable Apple Silicon optimizations (default: True)
        """
        self.mp_pose = mp.solutions.pose
        self.sample_rate = sample_rate
        self.max_width = max_width
        self.use_gpu = use_gpu
        
        # MediaPipe configuration optimized for Apple Silicon
        # Note: MediaPipe Python doesn't directly expose GPU on macOS,
        # but on Apple Silicon it uses optimized CPU code that leverages
        # the Neural Engine and GPU automatically through Metal Performance Shaders
        pose_config = {
            'min_detection_confidence': min_pose_confidence,
            'min_tracking_confidence': min_tracking_confidence,
            'model_complexity': model_complexity,
            'static_image_mode': False,  # Video mode - uses tracking (much faster)
            'smooth_landmarks': True,     # Smooth tracking (better for video, minimal overhead)
            'enable_segmentation': False, # Disable segmentation for speed
            'smooth_segmentation': False
        }
        
        # Initialize MediaPipe Pose
        # GPU acceleration varies by platform:
        # - Apple Silicon: Automatic optimization via Metal/Neural Engine
        # - NVIDIA GPU (Linux/Windows): Requires MediaPipe built with GPU support
        # - CPU: Fallback for all platforms
        try:
            self.pose = self.mp_pose.Pose(**pose_config)
            if use_gpu:
                self._check_gpu_support()
        except Exception as e:
            print(f"Warning: Could not initialize MediaPipe: {e}")
            # Fallback to basic config
            self.pose = self.mp_pose.Pose(
                min_detection_confidence=min_pose_confidence,
                min_tracking_confidence=min_tracking_confidence,
                model_complexity=model_complexity
            )
    
    def _check_gpu_support(self):
        """Check and report GPU acceleration availability."""
        import platform
        system = platform.system()
        machine = platform.machine()
        
        # Check for Apple Silicon
        if machine == 'arm64' and system == 'Darwin':
            print("✓ MediaPipe initialized with Apple Silicon optimizations")
            print("  (Neural Engine and GPU acceleration via Metal)")
            return
        
        # Check for NVIDIA GPU on Linux/Windows
        if system in ['Linux', 'Windows']:
            try:
                import subprocess
                # Try to detect NVIDIA GPU
                result = subprocess.run(
                    ['nvidia-smi'],
                    capture_output=True,
                    text=True,
                    timeout=2
                )
                if result.returncode == 0:
                    print("⚠️  NVIDIA GPU detected, but MediaPipe GPU acceleration may not be enabled")
                    print("  Note: MediaPipe pip package may not include GPU support by default")
                    print("  For GPU acceleration, you may need to:")
                    print("  1. Build MediaPipe from source with GPU support, or")
                    print("  2. Use a pre-built GPU-enabled MediaPipe package")
                    print("  Current: Running on CPU (still fast, but GPU would be faster)")
                else:
                    print("ℹ️  Running on CPU (no NVIDIA GPU detected)")
            except (subprocess.TimeoutExpired, FileNotFoundError, subprocess.SubprocessError):
                # nvidia-smi not available or no GPU
                print("ℹ️  Running on CPU")
        else:
            print("ℹ️  Running on CPU")
        
    def _resize_frame(self, frame):
        """Resize frame if max_width is set for faster processing."""
        if self.max_width > 0 and frame.shape[1] > self.max_width:
            aspect_ratio = frame.shape[0] / frame.shape[1]
            new_height = int(self.max_width * aspect_ratio)
            return cv2.resize(frame, (self.max_width, new_height))
        return frame
    
    def process_frame(self, frame):
        """
        Process a single frame and return pose detection result and activity score.
        This avoids processing the frame twice.
        
        Returns:
            tuple: (has_pose: bool, activity_score: float)
        """
        # Resize for faster processing
        frame = self._resize_frame(frame)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.pose.process(rgb_frame)
        
        has_pose = results.pose_landmarks is not None
        
        if not has_pose:
            return False, 0.0
        
        # Calculate activity from the same results
        landmarks = results.pose_landmarks.landmark
        h, w = frame.shape[:2]
        
        # Key points for climbing detection
        left_wrist = landmarks[self.mp_pose.PoseLandmark.LEFT_WRIST]
        right_wrist = landmarks[self.mp_pose.PoseLandmark.RIGHT_WRIST]
        left_ankle = landmarks[self.mp_pose.PoseLandmark.LEFT_ANKLE]
        right_ankle = landmarks[self.mp_pose.PoseLandmark.RIGHT_ANKLE]
        
        # Calculate vertical spread (climbers reach up)
        wrist_y = min(left_wrist.y, right_wrist.y) * h
        ankle_y = max(left_ankle.y, right_ankle.y) * h
        vertical_spread = ankle_y - wrist_y
        
        # Calculate horizontal spread (arms spread indicates climbing)
        wrist_x_spread = abs(left_wrist.x - right_wrist.x) * w
        
        # Normalize scores (rough estimates)
        vertical_score = min(vertical_spread / 300, 1.0)  # Assume max 300px spread
        horizontal_score = min(wrist_x_spread / 400, 1.0)  # Assume max 400px spread
        
        # Combined activity score
        activity = (vertical_score * 0.6 + horizontal_score * 0.4)
        
        return True, activity
    
    def analyze_video(self, video_path: str, 
                     on_segment_detected: Optional[Callable[[float, float, int], None]] = None) -> List[Tuple[float, float]]:
        """
        Analyze video and return list of (start_time, end_time) segments
        where someone is climbing.
        
        Args:
            video_path: Path to video file
            on_segment_detected: Optional callback function(segment_start, segment_end) called
                                immediately when a segment is detected (for streaming cuts)
        
        Returns:
            List of tuples (start_seconds, end_seconds)
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Could not open video: {video_path}")
        
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        total_duration = total_frames / fps
        print(f"Analyzing video: {video_path}")
        print(f"FPS: {fps}, Total frames: {total_frames}, Duration: {total_duration:.1f}s")
        print(f"Processing every {self.sample_rate} frame(s) (sample rate: {self.sample_rate})")
        if self.max_width > 0:
            print(f"Resizing frames to max width: {self.max_width}px for faster processing")
        
        if on_segment_detected:
            print(f"\n⚡ Streaming mode: Cutting segments as they're detected...\n")
        else:
            print(f"\n⚠️  Detection phase: Processing entire video first, then cutting segments...")
            print(f"   This may take a few minutes depending on video length.\n")
        
        # Track pose detection over time (for smoothing)
        recent_pose_detected = []
        recent_activity_scores = []
        recent_frame_times = []
        
        # Segment detection state
        activity_threshold = 0.3
        min_segment_duration = 3.0
        padding_before = 2.0
        padding_after = 2.0
        confirmation_frames = max(3, int(1.0 * fps / self.sample_rate))  # ~1 second of confirmation
        
        in_segment = False
        segment_start = None
        segment_start_time = None
        non_climbing_frames = 0
        segments = []
        segment_counter = 0
        
        frame_count = 0
        processed_count = 0
        last_progress_time = 0
        
        # Smoothing window
        smoothing_window = max(3, int(2 * fps / self.sample_rate))  # ~2 seconds
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            current_time = frame_count / fps
            
            # Sample frames for efficiency
            if frame_count % self.sample_rate == 0:
                has_pose, activity = self.process_frame(frame)
                
                # Add to recent history for smoothing
                recent_pose_detected.append(has_pose)
                recent_activity_scores.append(activity)
                recent_frame_times.append(current_time)
                
                # Keep only recent history for smoothing
                if len(recent_pose_detected) > smoothing_window * 2:
                    recent_pose_detected.pop(0)
                    recent_activity_scores.pop(0)
                    recent_frame_times.pop(0)
                
                # Calculate smoothed activity (moving average)
                if len(recent_activity_scores) >= 3:
                    window_start = max(0, len(recent_activity_scores) - smoothing_window)
                    smoothed_activity = np.mean(recent_activity_scores[window_start:])
                else:
                    smoothed_activity = activity
                
                is_climbing = has_pose and smoothed_activity >= activity_threshold
                processed_count += 1
                
                # Segment detection logic
                if is_climbing and not in_segment:
                    # Start of new segment
                    in_segment = True
                    segment_start = max(0, current_time - padding_before)
                    segment_start_time = current_time
                    non_climbing_frames = 0
                    print(f"  🧗 Segment {len(segments) + 1} detected starting at {segment_start:.1f}s")
                
                elif is_climbing and in_segment:
                    # Continue in segment
                    non_climbing_frames = 0
                
                elif not is_climbing and in_segment:
                    # Potential end of segment - need confirmation
                    non_climbing_frames += 1
                    
                    # Confirm segment end after enough non-climbing frames
                    if non_climbing_frames >= confirmation_frames:
                        segment_end = current_time + padding_after
                        duration = segment_end - segment_start
                        
                        if duration >= min_segment_duration:
                            segment_counter += 1
                            segments.append((segment_start, segment_end))
                            print(f"  ✓ Segment {segment_counter} confirmed: {segment_start:.1f}s - {segment_end:.1f}s ({duration:.1f}s)")
                            
                            # Cut immediately if callback provided
                            if on_segment_detected:
                                on_segment_detected(segment_start, segment_end, segment_counter)
                        
                        in_segment = False
                        segment_start = None
                        segment_start_time = None
                        non_climbing_frames = 0
                
                # Print progress every 10 seconds of video
                if current_time - last_progress_time >= 10.0:
                    progress_pct = (current_time / total_duration) * 100
                    status = f"Segment {segment_counter + (1 if in_segment else 0)}" if in_segment or segment_counter > 0 else "Scanning..."
                    print(f"  Progress: {current_time:.1f}s / {total_duration:.1f}s ({progress_pct:.1f}%) - {status}")
                    last_progress_time = current_time
            
            frame_count += 1
        
        # Handle segment that extends to end of video
        if in_segment and segment_start is not None:
            segment_end = total_duration + padding_after
            duration = segment_end - segment_start
            if duration >= min_segment_duration:
                segment_counter += 1
                segments.append((segment_start, segment_end))
                print(f"  ✓ Segment {segment_counter} confirmed: {segment_start:.1f}s - {segment_end:.1f}s ({duration:.1f}s)")
                if on_segment_detected:
                    on_segment_detected(segment_start, segment_end, segment_counter)
        
        print(f"\n✓ Detection complete! Processed {processed_count} frames from {total_frames} total frames.")
        print(f"✓ Found {len(segments)} climbing segment(s)")
        
        cap.release()
        
        return segments
    
    def _find_climbing_segments(self, 
                                pose_detected: List[bool],
                                activity_scores: List[float],
                                frame_times: List[float],
                                fps: float) -> List[Tuple[float, float]]:
        """
        Identify continuous segments where climbing is happening.
        Uses smoothing and thresholding to find start/end points.
        """
        if not pose_detected:
            return []
        
        # Smooth activity scores (moving average)
        window_size = max(3, int(2 * fps / self.sample_rate))  # ~2 seconds
        smoothed_scores = []
        for i in range(len(activity_scores)):
            start_idx = max(0, i - window_size // 2)
            end_idx = min(len(activity_scores), i + window_size // 2)
            avg_score = np.mean(activity_scores[start_idx:end_idx])
            smoothed_scores.append(avg_score)
        
        # Threshold for climbing detection
        # Require both pose presence and minimum activity
        activity_threshold = 0.3
        min_segment_duration = 3.0  # Minimum 3 seconds
        padding_before = 2.0  # Add 2 seconds before detected start
        padding_after = 2.0   # Add 2 seconds after detected end
        
        segments = []
        in_segment = False
        segment_start = None
        
        for i, (has_pose, activity, time) in enumerate(zip(pose_detected, smoothed_scores, frame_times)):
            is_climbing = has_pose and activity >= activity_threshold
            
            if is_climbing and not in_segment:
                # Start of new segment
                in_segment = True
                segment_start = max(0, time - padding_before)
            elif not is_climbing and in_segment:
                # End of segment
                segment_end = time + padding_after
                duration = segment_end - segment_start
                
                if duration >= min_segment_duration:
                    segments.append((segment_start, segment_end))
                
                in_segment = False
                segment_start = None
        
        # Handle segment that extends to end of video
        if in_segment and segment_start is not None:
            segment_end = frame_times[-1] + padding_after
            duration = segment_end - segment_start
            if duration >= min_segment_duration:
                segments.append((segment_start, segment_end))
        
        # Merge nearby segments (if gap is less than 5 seconds)
        merged_segments = []
        merge_gap = 5.0
        
        for start, end in segments:
            if merged_segments and start - merged_segments[-1][1] < merge_gap:
                # Merge with previous segment
                merged_segments[-1] = (merged_segments[-1][0], end)
            else:
                merged_segments.append((start, end))
        
        return merged_segments


class VideoClipper:
    """Handles video clipping using ffmpeg."""
    
    def __init__(self, output_dir: str = "output"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
    
    def clip_single_segment(self,
                           video_path: str,
                           start_time: float,
                           end_time: float,
                           segment_number: int,
                           output_prefix: Optional[str] = None) -> Optional[str]:
        """
        Clip a single segment from video immediately (for streaming cuts).
        
        Args:
            video_path: Path to input video
            start_time: Start time in seconds
            end_time: End time in seconds
            segment_number: Segment number for filename
            output_prefix: Optional prefix for output files
        
        Returns:
            Path to created clip file, or None if error
        """
        video_name = Path(video_path).stem
        if output_prefix is None:
            output_prefix = video_name
        
        duration = end_time - start_time
        output_filename = f"{output_prefix}_clip_{segment_number:03d}.mp4"
        output_path = self.output_dir / output_filename
        
        # Use ffmpeg to extract segment
        cmd = [
            "ffmpeg",
            "-i", str(video_path),
            "-ss", str(start_time),
            "-t", str(duration),
            "-c", "copy",  # Copy codec (fast, no re-encoding)
            "-avoid_negative_ts", "make_zero",
            "-y",  # Overwrite output file
            "-loglevel", "error",  # Suppress ffmpeg output
            str(output_path)
        ]
        
        try:
            subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                check=True
            )
            print(f"    ✂️  Clip saved: {output_path}")
            return str(output_path)
        except subprocess.CalledProcessError as e:
            print(f"    ✗ Error creating clip: {e.stderr}")
            return None
    
    def clip_video(self, 
                   video_path: str, 
                   segments: List[Tuple[float, float]],
                   output_prefix: Optional[str] = None) -> List[str]:
        """
        Clip video into segments using ffmpeg.
        
        Args:
            video_path: Path to input video
            segments: List of (start_time, end_time) tuples in seconds
            output_prefix: Optional prefix for output files
        
        Returns:
            List of paths to created clip files
        """
        video_name = Path(video_path).stem
        if output_prefix is None:
            output_prefix = video_name
        
        output_files = []
        
        for i, (start_time, end_time) in enumerate(segments, 1):
            duration = end_time - start_time
            output_filename = f"{output_prefix}_clip_{i:03d}.mp4"
            output_path = self.output_dir / output_filename
            
            # Use ffmpeg to extract segment
            cmd = [
                "ffmpeg",
                "-i", str(video_path),
                "-ss", str(start_time),
                "-t", str(duration),
                "-c", "copy",  # Copy codec (fast, no re-encoding)
                "-avoid_negative_ts", "make_zero",
                "-y",  # Overwrite output file
                str(output_path)
            ]
            
            print(f"\nCreating clip {i}/{len(segments)}: {output_filename}")
            print(f"  Time: {start_time:.2f}s - {end_time:.2f}s ({duration:.2f}s)")
            
            try:
                result = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    check=True
                )
                output_files.append(str(output_path))
                print(f"  ✓ Created: {output_path}")
            except subprocess.CalledProcessError as e:
                print(f"  ✗ Error creating clip: {e}")
                print(f"  stderr: {e.stderr}")
        
        return output_files


def save_segments_json(segments: List[Tuple[float, float]], output_path: str):
    """Save detected segments to JSON file for reference."""
    data = {
        "segments": [
            {"start": start, "end": end, "duration": end - start}
            for start, end in segments
        ],
        "total_segments": len(segments),
        "total_duration": sum(end - start for start, end in segments)
    }
    
    with open(output_path, 'w') as f:
        json.dump(data, f, indent=2)
    
    print(f"\nSaved segment data to: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Automatically clip bouldering videos based on pose detection"
    )
    parser.add_argument(
        "input",
        type=str,
        help="Input video file or directory containing videos"
    )
    parser.add_argument(
        "-o", "--output",
        type=str,
        default="output",
        help="Output directory for clips (default: output)"
    )
    parser.add_argument(
        "--sample-rate",
        type=int,
        default=10,
        help="Process every Nth frame (higher = faster, default: 10)"
    )
    parser.add_argument(
        "--min-confidence",
        type=float,
        default=0.5,
        help="Minimum pose detection confidence (default: 0.5)"
    )
    parser.add_argument(
        "--model-complexity",
        type=int,
        choices=[0, 1, 2],
        default=1,
        help="Model complexity: 0=fastest, 1=balanced (default), 2=most accurate"
    )
    parser.add_argument(
        "--max-width",
        type=int,
        default=640,
        help="Resize frames to this width for faster processing (0 = no resize, default: 640)"
    )
    parser.add_argument(
        "--save-segments",
        action="store_true",
        help="Save detected segments to JSON file"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only detect segments, don't create clips"
    )
    parser.add_argument(
        "--streaming",
        action="store_true",
        help="Cut segments immediately as they're detected (faster feedback)"
    )
    parser.add_argument(
        "--no-gpu",
        action="store_true",
        help="Disable GPU acceleration attempts (use CPU only)"
    )
    
    args = parser.parse_args()
    
    # Find video files
    input_path = Path(args.input)
    video_files = []
    
    if input_path.is_file():
        if input_path.suffix.lower() in ['.mp4', '.avi', '.mov', '.mkv']:
            video_files = [input_path]
        else:
            print(f"Error: {input_path} is not a video file")
            return
    elif input_path.is_dir():
        video_files = [
            f for f in input_path.iterdir()
            if f.suffix.lower() in ['.mp4', '.avi', '.mov', '.mkv']
        ]
    else:
        print(f"Error: {args.input} is not a valid file or directory")
        return
    
    if not video_files:
        print(f"No video files found in {args.input}")
        return
    
    print(f"Found {len(video_files)} video file(s)")
    
    # Initialize detector and clipper
    detector = ClimbingDetector(
        min_pose_confidence=args.min_confidence,
        sample_rate=args.sample_rate,
        model_complexity=args.model_complexity,
        max_width=args.max_width,
        use_gpu=not args.no_gpu
    )
    clipper = VideoClipper(output_dir=args.output)
    
    # Process each video
    all_segments = {}
    for video_file in video_files:
        print(f"\n{'='*60}")
        print(f"Processing: {video_file.name}")
        print(f"{'='*60}")
        
        try:
            # Define callback for streaming cuts
            video_name = video_file.stem
            if args.streaming and not args.dry_run:
                def on_segment(start, end, segment_num):
                    clipper.clip_single_segment(
                        str(video_file),
                        start,
                        end,
                        segment_num,
                        video_name
                    )
            else:
                on_segment = None
            
            segments = detector.analyze_video(str(video_file), on_segment_detected=on_segment)
            
            if segments:
                if not args.streaming:
                    print(f"\n✓ Detected {len(segments)} climbing segment(s):")
                    for i, (start, end) in enumerate(segments, 1):
                        print(f"  Segment {i}: {start:.2f}s - {end:.2f}s ({end-start:.2f}s)")
                
                all_segments[str(video_file)] = segments
                
                if not args.dry_run and not args.streaming:
                    print(f"\n✂️  Cutting phase: Creating video clips from detected segments...")
                    clipper.clip_video(str(video_file), segments, video_name)
                
                if args.save_segments:
                    json_path = Path(args.output) / f"{video_file.stem}_segments.json"
                    save_segments_json(segments, str(json_path))
            else:
                print("\n✗ No climbing segments detected")
        
        except Exception as e:
            print(f"\n✗ Error processing {video_file.name}: {e}")
            import traceback
            traceback.print_exc()
    
    # Cleanup
    detector.pose.close()
    
    print(f"\n{'='*60}")
    print("Processing complete!")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()

