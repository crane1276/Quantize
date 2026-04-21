#include "fp8_gemm_internal.h"
#include "fp8_gemm.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cublasLt.h>
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <memory>
#include <unordered_map>
#include <torch/extension.h>

namespace {

static bool mixlib_fp8_gemm_debug() {
    const char* e = std::getenv("MIXLIB_FP8_GEMM_DEBUG");
    return e && e[0] != '\0' && e[0] != '0';
}

static cublasLtHandle_t mixlib_fp8_lt_handle(c10::DeviceIndex device_index) {
    static std::mutex mu;
    static std::unordered_map<c10::DeviceIndex, cublasLtHandle_t> handles;
    std::lock_guard<std::mutex> lock(mu);
    auto it = handles.find(device_index);
    if (it != handles.end()) {
        return it->second;
    }
    cublasLtHandle_t h = nullptr;
    cublasStatus_t st = cublasLtCreate(&h);
    if (st != CUBLAS_STATUS_SUCCESS) {
        if (mixlib_fp8_gemm_debug()) {
            fprintf(stderr, "[mixlib fp8_gemm_forward] cublasLtCreate failed: %d\n", int(st));
        }
        return nullptr;
    }
    handles[device_index] = h;
    return h;
}

static cublasHandle_t mixlib_fp8_blas_handle(c10::DeviceIndex device_index) {
    static std::mutex mu;
    static std::unordered_map<c10::DeviceIndex, cublasHandle_t> handles;
    std::lock_guard<std::mutex> lock(mu);
    auto it = handles.find(device_index);
    if (it != handles.end()) {
        return it->second;
    }
    cublasHandle_t h = nullptr;
    cublasStatus_t st = cublasCreate(&h);
    if (st != CUBLAS_STATUS_SUCCESS) {
        if (mixlib_fp8_gemm_debug()) {
            fprintf(stderr, "[mixlib fp8_gemm_forward] cublasCreate failed: %d\n", int(st));
        }
        return nullptr;
    }
    cublasSetMathMode(h, CUBLAS_TENSOR_OP_MATH);
    handles[device_index] = h;
    return h;
}

static cublasStatus_t mixlib_fp8_set_layout_row_major(cublasLtMatrixLayout_t layout) {
    cublasLtOrder_t order = CUBLASLT_ORDER_ROW;
    return cublasLtMatrixLayoutSetAttribute(
        layout, CUBLASLT_MATRIX_LAYOUT_ORDER, &order, sizeof(order));
}

static void* mixlib_fp8_workspace(c10::DeviceIndex device_index, size_t bytes) {
    static std::mutex mu;
    static std::unordered_map<c10::DeviceIndex, torch::Tensor> ws_by_dev;
    std::lock_guard<std::mutex> lock(mu);
    auto it = ws_by_dev.find(device_index);
    if (it == ws_by_dev.end() || size_t(it->second.numel()) < bytes) {
        auto ws = torch::empty(
            {static_cast<long long>(bytes)},
            torch::TensorOptions().device(torch::kCUDA, device_index).dtype(torch::kUInt8));
        ws_by_dev[device_index] = ws;
        it = ws_by_dev.find(device_index);
    }
    return it->second.data_ptr();
}

struct Fp8AlgoKey {
    int device;
    int64_t m;
    int64_t n;
    int64_t k;
    bool fast_accum;
    bool operator==(const Fp8AlgoKey& other) const {
        return device == other.device && m == other.m && n == other.n && k == other.k &&
               fast_accum == other.fast_accum;
    }
};

struct Fp8AlgoKeyHash {
    size_t operator()(const Fp8AlgoKey& key) const {
        size_t h = std::hash<int>{}(key.device);
        h ^= std::hash<int64_t>{}(key.m) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        h ^= std::hash<int64_t>{}(key.n) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        h ^= std::hash<int64_t>{}(key.k) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        h ^= std::hash<int>{}(int(key.fast_accum)) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        return h;
    }
};

static std::mutex g_fp8_algo_cache_mu;
static std::unordered_map<Fp8AlgoKey, cublasLtMatmulHeuristicResult_t, Fp8AlgoKeyHash> g_fp8_algo_cache;

struct Fp8LtDescKey {
    int device;
    int64_t m;
    int64_t n;
    int64_t k;
    bool fast_accum;
    bool operator==(const Fp8LtDescKey& other) const {
        return device == other.device && m == other.m && n == other.n && k == other.k &&
               fast_accum == other.fast_accum;
    }
};

struct Fp8LtDescKeyHash {
    size_t operator()(const Fp8LtDescKey& key) const {
        size_t h = std::hash<int>{}(key.device);
        h ^= std::hash<int64_t>{}(key.m) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        h ^= std::hash<int64_t>{}(key.n) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        h ^= std::hash<int64_t>{}(key.k) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        h ^= std::hash<int>{}(int(key.fast_accum)) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        return h;
    }
};

struct Fp8LtDescPack {
    cublasLtMatmulDesc_t op_desc = nullptr;
    cublasLtMatrixLayout_t a_desc = nullptr;
    cublasLtMatrixLayout_t b_desc = nullptr;
    cublasLtMatrixLayout_t c_desc = nullptr;
    cublasLtMatrixLayout_t d_desc = nullptr;
    ~Fp8LtDescPack() {
        if (d_desc) cublasLtMatrixLayoutDestroy(d_desc);
        if (c_desc) cublasLtMatrixLayoutDestroy(c_desc);
        if (b_desc) cublasLtMatrixLayoutDestroy(b_desc);
        if (a_desc) cublasLtMatrixLayoutDestroy(a_desc);
        if (op_desc) cublasLtMatmulDescDestroy(op_desc);
    }
};

static std::mutex g_fp8_lt_desc_cache_mu;
static std::unordered_map<Fp8LtDescKey, std::shared_ptr<Fp8LtDescPack>, Fp8LtDescKeyHash> g_fp8_lt_desc_cache;

struct Fp16OutlierAlgoKey {
    int device;
    int64_t m;
    int64_t n;
    int64_t k;
    bool fast_accum;
    bool operator==(const Fp16OutlierAlgoKey& other) const {
        return device == other.device && m == other.m && n == other.n && k == other.k &&
               fast_accum == other.fast_accum;
    }
};

struct Fp16OutlierAlgoKeyHash {
    size_t operator()(const Fp16OutlierAlgoKey& key) const {
        size_t h = std::hash<int>{}(key.device);
        h ^= std::hash<int64_t>{}(key.m) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        h ^= std::hash<int64_t>{}(key.n) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        h ^= std::hash<int64_t>{}(key.k) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        h ^= std::hash<int>{}(int(key.fast_accum)) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        return h;
    }
};

static std::mutex g_fp16_outlier_algo_cache_mu;
static std::unordered_map<Fp16OutlierAlgoKey, cublasLtMatmulHeuristicResult_t, Fp16OutlierAlgoKeyHash>
    g_fp16_outlier_algo_cache;

struct Fp16LtDescKey {
    int device;
    int64_t m;
    int64_t n;
    int64_t k;
    bool fast_accum;
    bool operator==(const Fp16LtDescKey& other) const {
        return device == other.device && m == other.m && n == other.n && k == other.k &&
               fast_accum == other.fast_accum;
    }
};

struct Fp16LtDescKeyHash {
    size_t operator()(const Fp16LtDescKey& key) const {
        size_t h = std::hash<int>{}(key.device);
        h ^= std::hash<int64_t>{}(key.m) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        h ^= std::hash<int64_t>{}(key.n) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        h ^= std::hash<int64_t>{}(key.k) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        h ^= std::hash<int>{}(int(key.fast_accum)) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        return h;
    }
};

struct Fp16LtDescPack {
    cublasLtMatmulDesc_t op_desc = nullptr;
    cublasLtMatrixLayout_t a_desc = nullptr;
    cublasLtMatrixLayout_t b_desc = nullptr;
    cublasLtMatrixLayout_t c_desc = nullptr;
    cublasLtMatrixLayout_t d_desc = nullptr;
    ~Fp16LtDescPack() {
        if (d_desc) cublasLtMatrixLayoutDestroy(d_desc);
        if (c_desc) cublasLtMatrixLayoutDestroy(c_desc);
        if (b_desc) cublasLtMatrixLayoutDestroy(b_desc);
        if (a_desc) cublasLtMatrixLayoutDestroy(a_desc);
        if (op_desc) cublasLtMatmulDescDestroy(op_desc);
    }
};

static std::mutex g_fp16_lt_desc_cache_mu;
static std::unordered_map<Fp16LtDescKey, std::shared_ptr<Fp16LtDescPack>, Fp16LtDescKeyHash> g_fp16_lt_desc_cache;

struct Fp8ProfileStats {
    uint64_t main_calls = 0;
    uint64_t outlier_calls = 0;
    double main_ms = 0.0;
    double outlier_ms = 0.0;
};

static std::mutex g_fp8_profile_mu;
static Fp8ProfileStats g_fp8_profile_stats;

static bool mixlib_fp8_profile_enabled() {
    const char* e = std::getenv("MIXLIB_FP8_PROFILE");
    return e && e[0] != '\0' && e[0] != '0';
}

static void fp8_profile_add_main(float ms) {
    std::lock_guard<std::mutex> lock(g_fp8_profile_mu);
    g_fp8_profile_stats.main_calls += 1;
    g_fp8_profile_stats.main_ms += double(ms);
}

static void fp8_profile_add_outlier(float ms) {
    std::lock_guard<std::mutex> lock(g_fp8_profile_mu);
    g_fp8_profile_stats.outlier_calls += 1;
    g_fp8_profile_stats.outlier_ms += double(ms);
}

static bool mixlib_fp8_cached_algo_get(const Fp8AlgoKey& key, cublasLtMatmulHeuristicResult_t* out) {
    std::lock_guard<std::mutex> lock(g_fp8_algo_cache_mu);
    auto it = g_fp8_algo_cache.find(key);
    if (it == g_fp8_algo_cache.end()) {
        return false;
    }
    *out = it->second;
    return true;
}

static void mixlib_fp8_cached_algo_put(const Fp8AlgoKey& key, const cublasLtMatmulHeuristicResult_t& value) {
    std::lock_guard<std::mutex> lock(g_fp8_algo_cache_mu);
    g_fp8_algo_cache[key] = value;
}

static bool mixlib_env_on(const char* name, bool default_on) {
    const char* e = std::getenv(name);
    if (!e || e[0] == '\0') return default_on;
    return e[0] != '0';
}

static bool mixlib_fp16_cached_algo_get(const Fp16OutlierAlgoKey& key, cublasLtMatmulHeuristicResult_t* out) {
    std::lock_guard<std::mutex> lock(g_fp16_outlier_algo_cache_mu);
    auto it = g_fp16_outlier_algo_cache.find(key);
    if (it == g_fp16_outlier_algo_cache.end()) {
        return false;
    }
    *out = it->second;
    return true;
}

static void mixlib_fp16_cached_algo_put(const Fp16OutlierAlgoKey& key, const cublasLtMatmulHeuristicResult_t& value) {
    std::lock_guard<std::mutex> lock(g_fp16_outlier_algo_cache_mu);
    g_fp16_outlier_algo_cache[key] = value;
}

static std::shared_ptr<Fp8LtDescPack> mixlib_fp8_get_or_create_desc_pack(
    const Fp8LtDescKey& key,
    cublasStatus_t* st_out) {
    {
        std::lock_guard<std::mutex> lock(g_fp8_lt_desc_cache_mu);
        auto it = g_fp8_lt_desc_cache.find(key);
        if (it != g_fp8_lt_desc_cache.end()) {
            *st_out = CUBLAS_STATUS_SUCCESS;
            return it->second;
        }
    }

    auto pack = std::make_shared<Fp8LtDescPack>();
    cublasStatus_t st = cublasLtMatmulDescCreate(&pack->op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    if (st != CUBLAS_STATUS_SUCCESS) {
        *st_out = st;
        return nullptr;
    }
    cublasOperation_t transa = CUBLAS_OP_N;
    cublasOperation_t transb = CUBLAS_OP_T;
    st = cublasLtMatmulDescSetAttribute(pack->op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &transa, sizeof(transa));
    if (st != CUBLAS_STATUS_SUCCESS) {
        *st_out = st;
        return nullptr;
    }
    st = cublasLtMatmulDescSetAttribute(pack->op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &transb, sizeof(transb));
    if (st != CUBLAS_STATUS_SUCCESS) {
        *st_out = st;
        return nullptr;
    }
    cublasLtPointerMode_t pm = CUBLASLT_POINTER_MODE_HOST;
    st = cublasLtMatmulDescSetAttribute(pack->op_desc, CUBLASLT_MATMUL_DESC_POINTER_MODE, &pm, sizeof(pm));
    if (st != CUBLAS_STATUS_SUCCESS) {
        *st_out = st;
        return nullptr;
    }
    if (key.fast_accum) {
        int8_t fast_accum = 1;
        st = cublasLtMatmulDescSetAttribute(
            pack->op_desc, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fast_accum, sizeof(fast_accum));
        if (st != CUBLAS_STATUS_SUCCESS) {
            *st_out = st;
            return nullptr;
        }
    }
    st = cublasLtMatrixLayoutCreate(&pack->a_desc, CUDA_R_8F_E4M3, uint64_t(key.m), uint64_t(key.k), int64_t(key.k));
    if (st != CUBLAS_STATUS_SUCCESS) {
        *st_out = st;
        return nullptr;
    }
    st = cublasLtMatrixLayoutCreate(&pack->b_desc, CUDA_R_8F_E4M3, uint64_t(key.n), uint64_t(key.k), int64_t(key.k));
    if (st != CUBLAS_STATUS_SUCCESS) {
        *st_out = st;
        return nullptr;
    }
    st = cublasLtMatrixLayoutCreate(&pack->c_desc, CUDA_R_16F, uint64_t(key.m), uint64_t(key.n), int64_t(key.n));
    if (st != CUBLAS_STATUS_SUCCESS) {
        *st_out = st;
        return nullptr;
    }
    st = cublasLtMatrixLayoutCreate(&pack->d_desc, CUDA_R_16F, uint64_t(key.m), uint64_t(key.n), int64_t(key.n));
    if (st != CUBLAS_STATUS_SUCCESS) {
        *st_out = st;
        return nullptr;
    }
    st = mixlib_fp8_set_layout_row_major(pack->a_desc);
    if (st != CUBLAS_STATUS_SUCCESS) {
        *st_out = st;
        return nullptr;
    }
    st = mixlib_fp8_set_layout_row_major(pack->b_desc);
    if (st != CUBLAS_STATUS_SUCCESS) {
        *st_out = st;
        return nullptr;
    }
    st = mixlib_fp8_set_layout_row_major(pack->c_desc);
    if (st != CUBLAS_STATUS_SUCCESS) {
        *st_out = st;
        return nullptr;
    }
    st = mixlib_fp8_set_layout_row_major(pack->d_desc);
    if (st != CUBLAS_STATUS_SUCCESS) {
        *st_out = st;
        return nullptr;
    }

    {
        std::lock_guard<std::mutex> lock(g_fp8_lt_desc_cache_mu);
        auto [it, inserted] = g_fp8_lt_desc_cache.emplace(key, pack);
        *st_out = CUBLAS_STATUS_SUCCESS;
        return it->second;
    }
}

static std::shared_ptr<Fp16LtDescPack> mixlib_fp16_get_or_create_desc_pack(
    const Fp16LtDescKey& key,
    cublasStatus_t* st_out) {
    {
        std::lock_guard<std::mutex> lock(g_fp16_lt_desc_cache_mu);
        auto it = g_fp16_lt_desc_cache.find(key);
        if (it != g_fp16_lt_desc_cache.end()) {
            *st_out = CUBLAS_STATUS_SUCCESS;
            return it->second;
        }
    }

    auto pack = std::make_shared<Fp16LtDescPack>();
    const cublasComputeType_t compute_type = key.fast_accum ? CUBLAS_COMPUTE_16F : CUBLAS_COMPUTE_32F;
    cublasStatus_t st = cublasLtMatmulDescCreate(&pack->op_desc, compute_type, CUDA_R_32F);
    if (st != CUBLAS_STATUS_SUCCESS) {
        *st_out = st;
        return nullptr;
    }
    cublasOperation_t transa = CUBLAS_OP_N;
    cublasOperation_t transb = CUBLAS_OP_N;
    st = cublasLtMatmulDescSetAttribute(pack->op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &transa, sizeof(transa));
    if (st != CUBLAS_STATUS_SUCCESS) {
        *st_out = st;
        return nullptr;
    }
    st = cublasLtMatmulDescSetAttribute(pack->op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &transb, sizeof(transb));
    if (st != CUBLAS_STATUS_SUCCESS) {
        *st_out = st;
        return nullptr;
    }
    cublasLtPointerMode_t pm = CUBLASLT_POINTER_MODE_HOST;
    st = cublasLtMatmulDescSetAttribute(pack->op_desc, CUBLASLT_MATMUL_DESC_POINTER_MODE, &pm, sizeof(pm));
    if (st != CUBLAS_STATUS_SUCCESS) {
        *st_out = st;
        return nullptr;
    }

    st = cublasLtMatrixLayoutCreate(&pack->a_desc, CUDA_R_16F, uint64_t(key.m), uint64_t(key.k), int64_t(key.k));
    if (st != CUBLAS_STATUS_SUCCESS) {
        *st_out = st;
        return nullptr;
    }
    st = cublasLtMatrixLayoutCreate(&pack->b_desc, CUDA_R_16F, uint64_t(key.k), uint64_t(key.n), int64_t(key.n));
    if (st != CUBLAS_STATUS_SUCCESS) {
        *st_out = st;
        return nullptr;
    }
    st = cublasLtMatrixLayoutCreate(&pack->c_desc, CUDA_R_16F, uint64_t(key.m), uint64_t(key.n), int64_t(key.n));
    if (st != CUBLAS_STATUS_SUCCESS) {
        *st_out = st;
        return nullptr;
    }
    st = cublasLtMatrixLayoutCreate(&pack->d_desc, CUDA_R_16F, uint64_t(key.m), uint64_t(key.n), int64_t(key.n));
    if (st != CUBLAS_STATUS_SUCCESS) {
        *st_out = st;
        return nullptr;
    }
    st = mixlib_fp8_set_layout_row_major(pack->a_desc);
    if (st != CUBLAS_STATUS_SUCCESS) {
        *st_out = st;
        return nullptr;
    }
    st = mixlib_fp8_set_layout_row_major(pack->b_desc);
    if (st != CUBLAS_STATUS_SUCCESS) {
        *st_out = st;
        return nullptr;
    }
    st = mixlib_fp8_set_layout_row_major(pack->c_desc);
    if (st != CUBLAS_STATUS_SUCCESS) {
        *st_out = st;
        return nullptr;
    }
    st = mixlib_fp8_set_layout_row_major(pack->d_desc);
    if (st != CUBLAS_STATUS_SUCCESS) {
        *st_out = st;
        return nullptr;
    }

    {
        std::lock_guard<std::mutex> lock(g_fp16_lt_desc_cache_mu);
        auto [it, inserted] = g_fp16_lt_desc_cache.emplace(key, pack);
        *st_out = CUBLAS_STATUS_SUCCESS;
        return it->second;
    }
}

static bool mixlib_fp16_outlier_add_lt(
    const torch::Tensor& x_fp16_outliers,
    const torch::Tensor& w_fp16_outliers_t,
    torch::Tensor& out) {
    const int64_t m = out.size(0);
    const int64_t n = out.size(1);
    const int64_t k = x_fp16_outliers.size(1);
    const char* outlier_fast = std::getenv("MIXLIB_FP8_OUTLIER_FAST_ACCUM");
    const bool outlier_fast_accum = !(outlier_fast && outlier_fast[0] == '0');
    cublasStatus_t st = CUBLAS_STATUS_NOT_INITIALIZED;
    cublasLtHandle_t lt = mixlib_fp8_lt_handle(out.get_device());
    if (!lt) return false;

    auto a = x_fp16_outliers.contiguous();
    auto b = w_fp16_outliers_t.contiguous();
    Fp16LtDescKey desc_key{int(out.get_device()), m, n, k, outlier_fast_accum};
    std::shared_ptr<Fp16LtDescPack> pack = mixlib_fp16_get_or_create_desc_pack(desc_key, &st);
    if (st != CUBLAS_STATUS_SUCCESS || !pack) return false;

    void* workspace = mixlib_fp8_workspace(out.get_device(), 8 * 1024 * 1024);
    size_t workspace_size = workspace ? 8 * 1024 * 1024 : 0;
    cublasLtMatmulHeuristicResult_t heuristic_result = {};
    Fp16OutlierAlgoKey algo_key{int(out.get_device()), m, n, k, outlier_fast_accum};
    bool has_cached = mixlib_fp16_cached_algo_get(algo_key, &heuristic_result);
    int returned_results = 0;
    if (!has_cached) {
        cublasLtMatmulPreference_t pref = nullptr;
        st = cublasLtMatmulPreferenceCreate(&pref);
        if (st != CUBLAS_STATUS_SUCCESS) return false;
        st = cublasLtMatmulPreferenceSetAttribute(
            pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace_size, sizeof(workspace_size));
        if (st != CUBLAS_STATUS_SUCCESS) {
            cublasLtMatmulPreferenceDestroy(pref);
            return false;
        }
        st = cublasLtMatmulAlgoGetHeuristic(
            lt,
            pack->op_desc,
            pack->a_desc,
            pack->b_desc,
            pack->c_desc,
            pack->d_desc,
            pref,
            1,
            &heuristic_result,
            &returned_results);
        cublasLtMatmulPreferenceDestroy(pref);
        if (st != CUBLAS_STATUS_SUCCESS || returned_results == 0) return false;
        mixlib_fp16_cached_algo_put(algo_key, heuristic_result);
    }

    float alpha = 1.0f;
    float beta = 1.0f;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    st = cublasLtMatmul(
        lt,
        pack->op_desc,
        &alpha,
        a.data_ptr(),
        pack->a_desc,
        b.data_ptr(),
        pack->b_desc,
        &beta,
        out.data_ptr<at::Half>(),
        pack->c_desc,
        out.data_ptr<at::Half>(),
        pack->d_desc,
        &heuristic_result.algo,
        workspace,
        workspace_size,
        stream);
    return st == CUBLAS_STATUS_SUCCESS;
}

static torch::Tensor fp8_gemm_profile_snapshot_impl() {
    std::lock_guard<std::mutex> lock(g_fp8_profile_mu);
    auto out = torch::zeros({4}, torch::TensorOptions().dtype(torch::kFloat64).device(torch::kCPU));
    auto* p = out.data_ptr<double>();
    p[0] = static_cast<double>(g_fp8_profile_stats.main_calls);
    p[1] = static_cast<double>(g_fp8_profile_stats.outlier_calls);
    p[2] = g_fp8_profile_stats.main_ms;
    p[3] = g_fp8_profile_stats.outlier_ms;
    return out;
}

static void fp8_gemm_profile_reset_impl() {
    std::lock_guard<std::mutex> lock(g_fp8_profile_mu);
    g_fp8_profile_stats = Fp8ProfileStats{};
}

}  // namespace

torch::Tensor fp8_gemm_profile_snapshot() {
    return fp8_gemm_profile_snapshot_impl();
}

void fp8_gemm_profile_reset() {
    fp8_gemm_profile_reset_impl();
}

// FP8 main GEMM for MIXQ (cuBLASLt FP8 TC only; no FP16 fallback — align with INT8 mixlib-only policy).
// Optional CUTLASS path: MIXLIB_FP8_USE_CUTLASS_MAIN=1 tries mixlib_fp8_gemm_cutlass_try first.
static torch::Tensor fp8_gemm_forward_impl(
    const torch::Tensor& x_fp8,
    const torch::Tensor& w_fp8,
    const torch::Tensor& scale_a,
    const torch::Tensor& scale_b,
    const torch::Tensor* bias_fp16_opt) {
    TORCH_CHECK(x_fp8.is_cuda(), "fp8_gemm_forward: x_fp8 must be CUDA tensor");
    TORCH_CHECK(w_fp8.is_cuda(), "fp8_gemm_forward: w_fp8 must be CUDA tensor");
    TORCH_CHECK(scale_a.numel() == 1, "fp8_gemm_forward: scale_a must be scalar");
    TORCH_CHECK(scale_b.numel() == 1, "fp8_gemm_forward: scale_b must be scalar");
    if (bias_fp16_opt != nullptr) {
        TORCH_CHECK(bias_fp16_opt->is_cuda(), "fp8_gemm_forward: bias must be CUDA tensor");
        TORCH_CHECK(bias_fp16_opt->numel() == w_fp8.size(0), "fp8_gemm_forward: bias length mismatch with N");
    }

    const c10::cuda::CUDAGuard device_guard(x_fp8.get_device());

    const int64_t m = x_fp8.size(0);
    const int64_t k = x_fp8.size(1);
    const int64_t n = w_fp8.size(0);
    TORCH_CHECK(w_fp8.size(1) == k, "fp8_gemm_forward: K mismatch");

    auto xa = x_fp8.contiguous();
    auto wa = w_fp8.contiguous();
    auto scale_a_f = scale_a;
    if (scale_a.device() != x_fp8.device() || scale_a.scalar_type() != torch::kFloat32 || !scale_a.is_contiguous()) {
        scale_a_f = scale_a.to(x_fp8.device(), torch::kFloat32).contiguous();
    }
    auto scale_b_f = scale_b;
    if (scale_b.device() != w_fp8.device() || scale_b.scalar_type() != torch::kFloat32 || !scale_b.is_contiguous()) {
        scale_b_f = scale_b.to(w_fp8.device(), torch::kFloat32).contiguous();
    }

    {
        const char* use_cutlass = std::getenv("MIXLIB_FP8_USE_CUTLASS_MAIN");
        if (use_cutlass && use_cutlass[0] != '\0' && use_cutlass[0] != '0') {
            torch::Tensor via_cutlass =
                mixlib_fp8_gemm_cutlass_try(xa, wa, scale_a_f, scale_b_f, bias_fp16_opt);
            if (via_cutlass.defined()) {
                return via_cutlass;
            }
        }
    }

    auto out = torch::empty({m, n}, torch::TensorOptions().device(x_fp8.device()).dtype(torch::kFloat16));

    cublasLtHandle_t lt = mixlib_fp8_lt_handle(x_fp8.get_device());
    cublasLtMatmulDesc_t op_desc = nullptr;
    cublasLtMatrixLayout_t a_desc = nullptr, b_desc = nullptr, c_desc = nullptr, d_desc = nullptr;
    std::shared_ptr<Fp8LtDescPack> cached_desc;
    bool using_cached_desc = false;
    void* workspace = nullptr;
    size_t workspace_size = 32 * 1024 * 1024;
    cublasStatus_t st = CUBLAS_STATUS_NOT_INITIALIZED;
    int returned_results = 0;

    auto dbg_lt_fail = [&](const char* stage, cublasStatus_t code) {
        if (mixlib_fp8_gemm_debug()) {
            fprintf(
                stderr,
                "[mixlib fp8_gemm_forward] %s failed: cublasStatus=%d returned_results=%d\n",
                stage,
                int(code),
                returned_results);
        }
    };

    const bool profile_on = mixlib_fp8_profile_enabled();
    cudaEvent_t ev_start = nullptr;
    cudaEvent_t ev_end = nullptr;
    if (profile_on) {
        cudaEventCreate(&ev_start);
        cudaEventCreate(&ev_end);
    }

    do {
        if (!lt) {
            st = CUBLAS_STATUS_NOT_INITIALIZED;
            break;
        }

        const bool enable_fast_accum = mixlib_env_on("MIXLIB_FP8_GEMM_FAST_ACCUM", true);
        // Default ON: keep main GEMM descriptor path hot and reduce per-call setup.
        const bool enable_desc_cache = mixlib_env_on("MIXLIB_FP8_CACHE_DESC", true);
        // Default OFF: strict mode requires cached algo and skips heuristic search.
        const bool strict_cached_algo = mixlib_env_on("MIXLIB_FP8_STRICT_CACHED_ALGO", false);
        if (bias_fp16_opt == nullptr && enable_desc_cache) {
            Fp8LtDescKey desc_key{int(x_fp8.get_device()), m, n, k, enable_fast_accum};
            cached_desc = mixlib_fp8_get_or_create_desc_pack(desc_key, &st);
            if (st != CUBLAS_STATUS_SUCCESS || !cached_desc) {
                break;
            }
            using_cached_desc = true;
            op_desc = cached_desc->op_desc;
            a_desc = cached_desc->a_desc;
            b_desc = cached_desc->b_desc;
            c_desc = cached_desc->c_desc;
            d_desc = cached_desc->d_desc;
        } else {
            st = cublasLtMatmulDescCreate(&op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
            if (st != CUBLAS_STATUS_SUCCESS) break;
            cublasOperation_t transa = CUBLAS_OP_N;
            cublasOperation_t transb = CUBLAS_OP_T;
            st = cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &transa, sizeof(transa));
            if (st != CUBLAS_STATUS_SUCCESS) break;
            st = cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &transb, sizeof(transb));
            if (st != CUBLAS_STATUS_SUCCESS) break;
            cublasLtPointerMode_t pm = CUBLASLT_POINTER_MODE_HOST;
            st = cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_POINTER_MODE, &pm, sizeof(pm));
            if (st != CUBLAS_STATUS_SUCCESS) break;
            if (enable_fast_accum) {
                int8_t fast_accum = 1;
                st = cublasLtMatmulDescSetAttribute(
                    op_desc, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fast_accum, sizeof(fast_accum));
                if (st != CUBLAS_STATUS_SUCCESS) {
                    break;
                }
            }
            st = cublasLtMatrixLayoutCreate(&a_desc, CUDA_R_8F_E4M3, uint64_t(m), uint64_t(k), int64_t(k));
            if (st != CUBLAS_STATUS_SUCCESS) break;
            st = cublasLtMatrixLayoutCreate(&b_desc, CUDA_R_8F_E4M3, uint64_t(n), uint64_t(k), int64_t(k));
            if (st != CUBLAS_STATUS_SUCCESS) break;
            st = cublasLtMatrixLayoutCreate(&c_desc, CUDA_R_16F, uint64_t(m), uint64_t(n), int64_t(n));
            if (st != CUBLAS_STATUS_SUCCESS) break;
            st = cublasLtMatrixLayoutCreate(&d_desc, CUDA_R_16F, uint64_t(m), uint64_t(n), int64_t(n));
            if (st != CUBLAS_STATUS_SUCCESS) break;
            st = mixlib_fp8_set_layout_row_major(a_desc);
            if (st != CUBLAS_STATUS_SUCCESS) {
                break;
            }
            st = mixlib_fp8_set_layout_row_major(b_desc);
            if (st != CUBLAS_STATUS_SUCCESS) {
                break;
            }
            st = mixlib_fp8_set_layout_row_major(c_desc);
            if (st != CUBLAS_STATUS_SUCCESS) {
                break;
            }
            st = mixlib_fp8_set_layout_row_major(d_desc);
            if (st != CUBLAS_STATUS_SUCCESS) {
                break;
            }
        }

        if (bias_fp16_opt != nullptr) {
            cublasLtEpilogue_t epilogue = CUBLASLT_EPILOGUE_BIAS;
            st = cublasLtMatmulDescSetAttribute(
                op_desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue, sizeof(epilogue));
            if (st != CUBLAS_STATUS_SUCCESS) break;
            void* bias_ptr = const_cast<void*>(bias_fp16_opt->data_ptr());
            st = cublasLtMatmulDescSetAttribute(
                op_desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias_ptr, sizeof(bias_ptr));
            if (st != CUBLAS_STATUS_SUCCESS) break;
        }

        const void* scale_a_ptr = scale_a_f.data_ptr<float>();
        const void* scale_b_ptr = scale_b_f.data_ptr<float>();
        st = cublasLtMatmulDescSetAttribute(
            op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &scale_a_ptr, sizeof(scale_a_ptr));
        if (st != CUBLAS_STATUS_SUCCESS) break;
        st = cublasLtMatmulDescSetAttribute(
            op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &scale_b_ptr, sizeof(scale_b_ptr));
        if (st != CUBLAS_STATUS_SUCCESS) break;

        workspace = mixlib_fp8_workspace(x_fp8.get_device(), workspace_size);
        if (!workspace) {
            if (mixlib_fp8_gemm_debug()) {
                fprintf(stderr, "[mixlib fp8_gemm_forward] workspace cache unavailable; retry with 0 workspace\n");
            }
            workspace_size = 0;
        }

        cublasLtMatmulHeuristicResult_t heuristic_result = {};
        Fp8AlgoKey key{int(x_fp8.get_device()), m, n, k, enable_fast_accum};
        bool has_cached_algo = mixlib_fp8_cached_algo_get(key, &heuristic_result);
        if (!has_cached_algo) {
            if (strict_cached_algo) {
                st = CUBLAS_STATUS_NOT_SUPPORTED;
                if (mixlib_fp8_gemm_debug()) {
                    fprintf(
                        stderr,
                        "[mixlib fp8_gemm_forward] strict cached algo enabled but cache miss for (m=%lld,n=%lld,k=%lld)\n",
                        static_cast<long long>(m),
                        static_cast<long long>(n),
                        static_cast<long long>(k));
                }
                break;
            }
            cublasLtMatmulPreference_t pref = nullptr;
            st = cublasLtMatmulPreferenceCreate(&pref);
            if (st != CUBLAS_STATUS_SUCCESS) break;
            st = cublasLtMatmulPreferenceSetAttribute(
                pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace_size, sizeof(workspace_size));
            if (st != CUBLAS_STATUS_SUCCESS) {
                cublasLtMatmulPreferenceDestroy(pref);
                break;
            }
            returned_results = 0;
            st = cublasLtMatmulAlgoGetHeuristic(
                lt,
                op_desc,
                a_desc,
                b_desc,
                c_desc,
                d_desc,
                pref,
                1,
                &heuristic_result,
                &returned_results);
            cublasLtMatmulPreferenceDestroy(pref);
            if (st != CUBLAS_STATUS_SUCCESS) {
                dbg_lt_fail("cublasLtMatmulAlgoGetHeuristic", st);
                break;
            }
            if (returned_results == 0) {
                if (mixlib_fp8_gemm_debug()) {
                    fprintf(
                        stderr,
                        "[mixlib fp8_gemm_forward] heuristic returned 0 algos (unsupported problem?)\n");
                }
                st = CUBLAS_STATUS_NOT_SUPPORTED;
                break;
            }
            mixlib_fp8_cached_algo_put(key, heuristic_result);
        } else {
            returned_results = 1;
        }

        float alpha_host = 1.0f;
        float beta_host = 0.0f;
        cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
        if (profile_on) {
            cudaEventRecord(ev_start, stream);
        }
        st = cublasLtMatmul(
            lt,
            op_desc,
            &alpha_host,
            xa.data_ptr(),
            a_desc,
            wa.data_ptr(),
            b_desc,
            &beta_host,
            nullptr,
            c_desc,
            out.data_ptr<at::Half>(),
            d_desc,
            &heuristic_result.algo,
            workspace,
            workspace_size,
            stream);
        if (profile_on) {
            cudaEventRecord(ev_end, stream);
            cudaEventSynchronize(ev_end);
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, ev_start, ev_end);
            fp8_profile_add_main(ms);
        }
        if (st != CUBLAS_STATUS_SUCCESS) {
            dbg_lt_fail("cublasLtMatmul", st);
        }
    } while (false);

    if (ev_end) cudaEventDestroy(ev_end);
    if (ev_start) cudaEventDestroy(ev_start);

    if (!using_cached_desc && d_desc) {
        cublasLtMatrixLayoutDestroy(d_desc);
    }
    if (!using_cached_desc && c_desc) {
        cublasLtMatrixLayoutDestroy(c_desc);
    }
    if (!using_cached_desc && b_desc) {
        cublasLtMatrixLayoutDestroy(b_desc);
    }
    if (!using_cached_desc && a_desc) {
        cublasLtMatrixLayoutDestroy(a_desc);
    }
    if (!using_cached_desc && op_desc) {
        cublasLtMatmulDescDestroy(op_desc);
    }

    TORCH_CHECK(
        st == CUBLAS_STATUS_SUCCESS,
        "fp8_gemm_forward: cuBLASLt FP8 matmul failed (no fallback). cublasStatus=",
        int(st),
        " returned_results=",
        returned_results,
        ". Set MIXLIB_FP8_GEMM_DEBUG=1 for stderr diagnostics.");
    return out;
}

torch::Tensor fp8_gemm_forward(
    const torch::Tensor& x_fp8,
    const torch::Tensor& w_fp8,
    const torch::Tensor& scale_a,
    const torch::Tensor& scale_b) {
    return fp8_gemm_forward_impl(x_fp8, w_fp8, scale_a, scale_b, nullptr);
}

torch::Tensor fp8_gemm_forward_fused(
    const torch::Tensor& x_fp8,
    const torch::Tensor& w_fp8,
    const torch::Tensor& scale_a,
    const torch::Tensor& scale_b,
    const torch::Tensor& x_fp16_outliers,
    const torch::Tensor& w_fp16_outliers_t,
    const torch::Tensor& bias_fp16) {
    const bool profile_on = mixlib_fp8_profile_enabled();
    const bool has_bias = bias_fp16.defined() && bias_fp16.numel() > 0;
    auto out = fp8_gemm_forward_impl(
        x_fp8, w_fp8, scale_a, scale_b, has_bias ? &bias_fp16 : nullptr);
    if (x_fp16_outliers.defined() && x_fp16_outliers.numel() > 0) {
        TORCH_CHECK(
            w_fp16_outliers_t.defined() && w_fp16_outliers_t.numel() > 0,
            "fp8_gemm_forward_fused: w_fp16_outliers_t must be non-empty when x_fp16_outliers is provided");
        TORCH_CHECK(
            x_fp16_outliers.is_cuda() && w_fp16_outliers_t.is_cuda(),
            "fp8_gemm_forward_fused: outlier tensors must be CUDA");
        TORCH_CHECK(
            x_fp16_outliers.dim() == 2 && w_fp16_outliers_t.dim() == 2 && out.dim() == 2,
            "fp8_gemm_forward_fused: expected 2D tensors for outlier fused GEMM");
        const int64_t m = out.size(0);
        const int64_t n = out.size(1);
        const int64_t kf = x_fp16_outliers.size(1);
        TORCH_CHECK(
            x_fp16_outliers.size(0) == m && w_fp16_outliers_t.size(0) == kf && w_fp16_outliers_t.size(1) == n,
            "fp8_gemm_forward_fused: outlier shapes mismatch");
        cublasHandle_t blas = nullptr;
        cudaEvent_t ev_start = nullptr;
        cudaEvent_t ev_end = nullptr;
        if (profile_on) {
            cudaEventCreate(&ev_start);
            cudaEventCreate(&ev_end);
            cudaEventRecord(ev_start, at::cuda::getCurrentCUDAStream().stream());
        }
        const char* use_outlier_lt_env = std::getenv("MIXLIB_FP8_OUTLIER_USE_LT");
        const bool use_outlier_lt = (use_outlier_lt_env && use_outlier_lt_env[0] != '\0' && use_outlier_lt_env[0] != '0');
        bool ok = false;
        if (use_outlier_lt) {
            ok = mixlib_fp16_outlier_add_lt(x_fp16_outliers, w_fp16_outliers_t, out);
        }
        if (!ok) {
            // Fallback for unsupported sizes/algos.
            blas = mixlib_fp8_blas_handle(out.get_device());
            TORCH_CHECK(blas != nullptr, "fp8_gemm_forward_fused: cublas handle init failed");
            cublasStatus_t st_stream = cublasSetStream(blas, at::cuda::getCurrentCUDAStream().stream());
            TORCH_CHECK(st_stream == CUBLAS_STATUS_SUCCESS, "fp8_gemm_forward_fused: cublasSetStream failed");
            const float alpha = 1.0f;
            const float beta = 1.0f;
            const char* outlier_fast = std::getenv("MIXLIB_FP8_OUTLIER_FAST_ACCUM");
            const bool outlier_fast_accum = !(outlier_fast && outlier_fast[0] == '0');
            const cublasComputeType_t outlier_compute =
                outlier_fast_accum ? CUBLAS_COMPUTE_16F : CUBLAS_COMPUTE_32F;
            cublasStatus_t st = cublasGemmEx(
                blas,
                CUBLAS_OP_N,
                CUBLAS_OP_N,
                int(n),
                int(m),
                int(kf),
                &alpha,
                w_fp16_outliers_t.data_ptr<at::Half>(),
                CUDA_R_16F,
                int(n),
                x_fp16_outliers.data_ptr<at::Half>(),
                CUDA_R_16F,
                int(kf),
                &beta,
                out.data_ptr<at::Half>(),
                CUDA_R_16F,
                int(n),
                outlier_compute,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            TORCH_CHECK(st == CUBLAS_STATUS_SUCCESS, "fp8_gemm_forward_fused: cublasGemmEx outlier add failed");
        }
        if (profile_on) {
            cudaEventRecord(ev_end, at::cuda::getCurrentCUDAStream().stream());
            cudaEventSynchronize(ev_end);
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, ev_start, ev_end);
            fp8_profile_add_outlier(ms);
            cudaEventDestroy(ev_end);
            cudaEventDestroy(ev_start);
        }
    }
    return out;
}
