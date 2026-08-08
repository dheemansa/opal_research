#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <algorithm>
#include <iostream>
#include <stdexcept>

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

namespace py = pybind11;

py::array_t<uint8_t> load_image(const std::string& filepath, int max_dim = 200) {
    int w, h, channels;
    // Force 3 channels (RGB)
    unsigned char* img_data = stbi_load(filepath.c_str(), &w, &h, &channels, 3);
    
    if (!img_data) {
        throw std::runtime_error("Failed to load image: " + filepath);
    }

    int target_w = w;
    int target_h = h;

    if (w > max_dim || h > max_dim) {
        if (w > h) {
            target_w = max_dim;
            target_h = std::max(1, (h * max_dim) / w);
        } else {
            target_h = max_dim;
            target_w = std::max(1, (w * max_dim) / h);
        }
    }

    // Allocate numpy array
    auto result = py::array_t<uint8_t>({target_h, target_w, 3});
    auto buf = result.request();
    uint8_t* ptr = static_cast<uint8_t*>(buf.ptr);

    // Nearest neighbor subsampling using striding
    for (int y = 0; y < target_h; ++y) {
        int src_y = (y * h) / target_h;
        for (int x = 0; x < target_w; ++x) {
            int src_x = (x * w) / target_w;
            int src_index = (src_y * w + src_x) * 3;
            int dst_index = (y * target_w + x) * 3;
            
            ptr[dst_index + 0] = img_data[src_index + 0];
            ptr[dst_index + 1] = img_data[src_index + 1];
            ptr[dst_index + 2] = img_data[src_index + 2];
        }
    }

    stbi_image_free(img_data);
    return result;
}

PYBIND11_MODULE(fast_loader, m) {
    m.doc() = "Fast image loader and subsampler using stb_image";
    m.def("load_image", &load_image, "Load and subsample an image", py::arg("filepath"), py::arg("max_dim") = 200);
}
