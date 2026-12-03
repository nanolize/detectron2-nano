// Copyright (c) Facebook, Inc. and its affiliates.
// @lint-ignore-every CLANGTIDY
// Example: inference with a Mask R-CNN TorchScript model that ./export_model.py
// exported with the export method tracing, caffe2_tracing or scripting.

#include <opencv2/opencv.hpp>
#include <iostream>
#include <string>

#include <c10/cuda/CUDAStream.h>
#include <torch/csrc/autograd/grad_mode.h>
#include <torch/csrc/jit/runtime/graph_executor.h>
#include <torch/script.h>

// only needed for export_method=tracing
#include <torchvision/vision.h> // @oss-only
// @fb-only: #include <torchvision/csrc/vision.h>

using namespace std;

// The image as a float CHW tensor on the device.
torch::Tensor to_chw(cv::Mat& img, c10::Device device) {
  auto hwc = torch::from_blob(img.data, {img.rows, img.cols, 3}, torch::kUInt8);
  return hwc.to(device, torch::kFloat).permute({2, 0, 1}).contiguous();
}

// The model input for an image, in the format of the export method.
c10::IValue
get_inputs(const std::string& method, cv::Mat& img, c10::Device device) {
  auto chw = to_chw(img, device);
  if (method == "tracing")
    return chw;
  if (method == "caffe2_tracing") {
    // Unlike tracing, caffe2_tracing does not pad inside the graph, and FPN
    // models need sizes divisible by 32.
    assert(img.rows % 32 == 0 && img.cols % 32 == 0);
    std::array<float, 3> hw_scale{img.rows * 1.0f, img.cols * 1.0f, 1.0f};
    auto im_info = torch::from_blob(hw_scale.data(), {1, 3}).clone().to(device);
    return std::make_tuple(chw.unsqueeze(0), im_info);
  }
  if (method == "scripting") {
    // A scripted model takes a Tuple[Dict[str, Tensor]].
    c10::Dict<std::string, torch::Tensor> named;
    named.insert("image", chw);
    return std::make_tuple(named);
  }
  abort();
}

struct MaskRCNNOutputs {
  at::Tensor pred_boxes, pred_classes, pred_masks, scores;
  int num_instances() const {
    return pred_boxes.sizes()[0];
  }
};

// The tensors of the model output, whose layout depends on the export method.
MaskRCNNOutputs get_outputs(const std::string& method, c10::IValue outputs) {
  if (method == "scripting") {
    // The ScriptableAdapter of export_model.py returns List[Dict[str, Any]].
    auto fields = outputs.toList().get(0).toGenericDict();
    return MaskRCNNOutputs{
        fields.at("pred_boxes").toTensor(),
        fields.at("pred_classes").toTensor(),
        fields.at("pred_masks").toTensor(),
        fields.at("scores").toTensor()};
  }
  if (method != "tracing" && method != "caffe2_tracing")
    abort();
  // tracing orders the fields of Instances by name: boxes, classes, masks,
  // scores. caffe2 models use the legacy order boxes, scores, classes, masks.
  const bool legacy = method == "caffe2_tracing";
  auto fields = outputs.toTuple()->elements();
  return MaskRCNNOutputs{
      fields[0].toTensor(),
      fields[legacy ? 2 : 1].toTensor(),
      fields[legacy ? 3 : 2].toTensor(),
      fields[legacy ? 1 : 3].toTensor()};
}

int main(int argc, const char* argv[]) {
  if (argc != 4) {
    cerr << R"xx(
Usage:
   ./torchscript_mask_rcnn model.ts input.jpg EXPORT_METHOD

   EXPORT_METHOD can be "tracing", "caffe2_tracing" or "scripting".
)xx";
    return 1;
  }
  std::string image_file = argv[2];
  std::string export_method = argv[3];
  assert(
      export_method == "caffe2_tracing" || export_method == "tracing" ||
      export_method == "scripting");

  torch::jit::FusionStrategy strat = {{torch::jit::FusionBehavior::DYNAMIC, 1}};
  torch::jit::setFusionStrategy(strat);
  torch::autograd::AutoGradMode guard(false);
  auto module = torch::jit::load(argv[1]);

  // The whole model is taken to be on the device of its first buffer.
  assert(module.buffers().size() > 0);
  auto device = (*begin(module.buffers())).device();

  cv::Mat input_img = cv::imread(image_file, cv::IMREAD_COLOR);
  auto inputs = get_inputs(export_method, input_img, device);

  auto run = [&]() {
    auto result = module.forward({inputs});
    if (device.is_cuda())
      c10::cuda::getCurrentCUDAStream().synchronize();
    return result;
  };
  auto output = run();

  // Benchmark: one more warmup run, then the timed ones.
  const int N_benchmark = 3, N_warmup = 1;
  for (int i = 0; i < N_warmup; ++i)
    output = run();
  auto start_time = chrono::high_resolution_clock::now();
  for (int i = 0; i < N_benchmark; ++i)
    output = run();
  auto end_time = chrono::high_resolution_clock::now();
  auto ms = chrono::duration_cast<chrono::microseconds>(end_time - start_time)
                .count();
  cout << "Latency (should vary with different inputs): "
       << ms * 1.0 / 1e6 / N_benchmark << " seconds" << endl;

  auto rcnn_outputs = get_outputs(export_method, output);
  cout << "Number of detected objects: " << rcnn_outputs.num_instances()
       << endl;

  auto describe = [](const char* name, const at::Tensor& t) {
    cout << name << ": " << t.toString() << " " << t.sizes() << endl;
  };
  describe("pred_boxes", rcnn_outputs.pred_boxes);
  describe("scores", rcnn_outputs.scores);
  describe("pred_classes", rcnn_outputs.pred_classes);
  describe("pred_masks", rcnn_outputs.pred_masks);

  cout << rcnn_outputs.pred_boxes << endl;
  return 0;
}
