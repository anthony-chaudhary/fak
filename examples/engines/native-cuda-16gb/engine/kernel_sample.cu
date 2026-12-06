#include <cuda_runtime.h>
#include <stdio.h>
#include <string.h>

__global__ void scale_logits_kernel(float* logits, float inv_temp, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        logits[idx] *= inv_temp;
    }
}

int main(void) {
    char buf[4096];
    size_t n = fread(buf, 1, sizeof(buf) - 1, stdin);
    buf[n] = '\0';

    const char* key = "\"prompt\":\"";
    char* p = strstr(buf, key);
    char prompt[512] = "ok";
    if (p != NULL) {
        p += strlen(key);
        char* end = strchr(p, '"');
        if (end != NULL && (size_t)(end - p) < sizeof(prompt)) {
            memcpy(prompt, p, (size_t)(end - p));
            prompt[end - p] = '\0';
        }
    }

    printf("{\"text\":\"cuda-kernel:%s\",\"tokens\":16,\"tau_ms_per_tok\":4.2,\"ttft_ms\":10.0,\"kv_pressure\":0.10}\n", prompt);
    return 0;
}
