// bin/pose_detector.dart
// Copyright (c) 2025, xAI. Adapted from official Dart FFI examples.

import 'dart:ffi';
import 'dart:io';
import 'dart:typed_data';
import 'package:ffi/ffi.dart';
import 'package:image/image.dart' as img_lib;
import 'package:path/path.dart' as p;

// C function signatures (native types)
typedef CreatePoseLandmarkerNative =
    Pointer<Void> Function(
      Pointer<Utf8> modelPath,
      Int32 numPoses,
      Float minConfidence,
    );
typedef DetectPosesNative =
    Pointer<Utf8> Function(
      Pointer<Void> handle,
      Pointer<Uint8> imageData,
      Int32 width,
      Int32 height,
      Int32 channels,
    );
typedef DestroyPoseLandmarkerNative = Void Function(Pointer<Void> handle);

// Dart function signatures (host types)
typedef CreatePoseLandmarkerDart =
    Pointer<Void> Function(
      Pointer<Utf8> modelPath,
      int numPoses,
      double minConfidence,
    );
typedef DetectPosesDart =
    Pointer<Utf8> Function(
      Pointer<Void> handle,
      Pointer<Uint8> imageData,
      int width,
      int height,
      int channels,
    );
typedef DestroyPoseLandmarkerDart = void Function(Pointer<Void> handle);

void main(List<String> args) async {
  if (args.isEmpty) {
    print('Usage: dart run bin/pose_detector.dart <image.jpg>');
    exit(1);
  }

  final imagePath = args[0];

  // Preload the MediaPipe library first to ensure proper initialization order
  final mediapipeLibPath = p.join(
    Directory.current.path,
    'libpose_landmarker.dylib',
  );
  try {
    DynamicLibrary.open(mediapipeLibPath);
  } catch (e) {
    print('Warning: Could not preload MediaPipe library: $e');
  }

  // Determine library path (macOS dylib)
  var libraryPath = p.join(
    Directory.current.path,
    'libmediapipe_pose.dylib', // The merged lib we'll compile in Step 5
  );
  final dylib = DynamicLibrary.open(libraryPath);

  // Lookup and bind each function using NativeFunction -> asFunction
  final createPointer = dylib
      .lookup<NativeFunction<CreatePoseLandmarkerNative>>(
        'create_pose_landmarker',
      );
  final create = createPointer.asFunction<CreatePoseLandmarkerDart>();

  final detectPointer = dylib.lookup<NativeFunction<DetectPosesNative>>(
    'detect_poses',
  );
  final detect = detectPointer.asFunction<DetectPosesDart>();

  final destroyPointer = dylib
      .lookup<NativeFunction<DestroyPoseLandmarkerNative>>(
        'destroy_pose_landmarker',
      );
  final destroy = destroyPointer.asFunction<DestroyPoseLandmarkerDart>();

  // Create landmarker
  final modelPath = 'pose_landmarker_full.task'.toNativeUtf8();
  final handle = create(modelPath, 1, 0.5); // 1 pose, 50% confidence
  malloc.free(modelPath);

  if (handle.address == 0) {
    print('Failed to create PoseLandmarker');
    exit(1);
  }

  // Load and convert image to RGB bytes
  final bytes = await File(imagePath).readAsBytes();
  final image = img_lib.decodeImage(bytes);
  if (image == null) {
    print('Could not decode image');
    destroy(handle);
    exit(1);
  }

  final rgb = Uint8List(image.width * image.height * 3);
  int idx = 0;
  for (final pixel in image.data!) {
    rgb[idx++] = pixel.r.toInt();
    rgb[idx++] = pixel.g.toInt();
    rgb[idx++] = pixel.b.toInt();
  }

  final rgbPtr = malloc<Uint8>(rgb.length);
  rgbPtr.asTypedList(rgb.length).setAll(0, rgb);

  // Run inference
  final resultPtr = detect(handle, rgbPtr, image.width, image.height, 3);
  final resultJson = resultPtr.cast<Utf8>().toDartString();
  print('Pose landmarks (normalized coordinates):\n$resultJson');

  // Cleanup
  malloc.free(rgbPtr);
  final resultCStr = resultPtr.cast<Char>(); // For free (as new char[] in C++)
  malloc.free(resultCStr);
  destroy(handle);
}
