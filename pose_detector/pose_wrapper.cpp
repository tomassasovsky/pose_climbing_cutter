// pose_wrapper.cpp
// Simple C wrapper for MediaPipe Pose Landmarker (IMAGE mode only).

#include <mediapipe/framework/formats/image_frame.h>
#include <mediapipe/tasks/cc/vision/core/image_processing_options.h>
#include <mediapipe/tasks/cc/vision/pose_landmarker/pose_landmarker.h>
#include <mediapipe/tasks/cc/vision/pose_landmarker/pose_landmarker_result.h>
#include <nlohmann/json.hpp>

#include <cstring>
#include <memory>
#include <string>
#include <vector>

using json = nlohmann::json;
using namespace mediapipe;
using namespace mediapipe::tasks::vision::pose_landmarker;

// Force initialization of static data
__attribute__((constructor))
static void init_library() {
  // This ensures protobuf and other static initializers run
  // before any other code in the library
}

extern "C" {

void* create_pose_landmarker(const char* model_path, int num_poses, float min_confidence) {
  auto options = std::make_unique<PoseLandmarkerOptions>();
  options->base_options.model_asset_path = model_path;
  options->running_mode = tasks::vision::core::RunningMode::IMAGE;
  options->num_poses = num_poses;
  options->min_pose_detection_confidence = min_confidence;
  options->min_pose_presence_confidence = min_confidence;

  auto landmarker = PoseLandmarker::Create(std::move(options));
  if (!landmarker.ok()) {
    return nullptr;
  }
  // Return raw pointer to unique_ptr for ownership transfer
  return landmarker.value().release();
}

char* detect_poses(void* handle, const unsigned char* data, int width, int height, int channels) {
  if (!handle) {
    return strdup("Error: Invalid handle");
  }

  auto* landmarker = static_cast<PoseLandmarker*>(handle);
  tasks::vision::core::ImageProcessingOptions processing_options;

  // Create ImageFrame (SRGB format, copy data for safety)
  ImageFormat::Format format = (channels == 3) ? ImageFormat::SRGB : ImageFormat::SRGBA;
  
  // Create ImageFrame with default alignment and copy the pixel data
  auto frame = std::make_shared<ImageFrame>(format, width, height);
  const int row_size_bytes = width * channels;
  const int total_size = height * row_size_bytes;
  
  // Copy pixel data row by row to handle potential alignment
  uint8_t* dst = frame->MutablePixelData();
  const uint8_t* src = data;
  for (int i = 0; i < height; ++i) {
    std::memcpy(dst + i * frame->WidthStep(), src + i * row_size_bytes, row_size_bytes);
  }

  Image image(frame);

  auto result = landmarker->Detect(image, processing_options);
  if (!result.ok()) {
    std::string error_msg = "Error: " + std::string(result.status().message());
    return strdup(error_msg.c_str());
  }

  // Convert to JSON array of poses (each with 33 landmarks)
  json output = json::array();
  for (const auto& normalized_landmarks : result->pose_landmarks) {
    json person = json::array();
    for (const auto& lm : normalized_landmarks.landmarks) {
      json landmark_obj = {
          {"x", lm.x},
          {"y", lm.y},
          {"z", lm.z}
      };
      if (lm.visibility.has_value()) {
        landmark_obj["visibility"] = lm.visibility.value();
      }
      person.push_back(landmark_obj);
    }
    output.push_back(person);
  }

  std::string json_str = output.dump(2);  // Pretty-print with indent
  char* c_str = new char[json_str.length() + 1];
  strcpy(c_str, json_str.c_str());
  return c_str;
}

void destroy_pose_landmarker(void* handle) {
  if (handle) {
    delete static_cast<PoseLandmarker*>(handle);
  }
}

}  // extern "C"