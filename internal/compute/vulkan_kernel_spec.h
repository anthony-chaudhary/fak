#ifndef FAK_VULKAN_KERNEL_SPEC_H
#define FAK_VULKAN_KERNEL_SPEC_H

#include <cstdint>

namespace fak::vulkan::kernelspec {

enum class Module : uint8_t {
    Generic,
    BoundedOnly,
    Q3TokenPanel,
    Q2TokenPanel,
    RoutedSwiGLUPanelRow,
    RoutedDownPanelRow,
    IndexScaleBF16,
    RoutedSwiGLUPanelChunk,
    RoutedDownPanelChunk,
    Q2KTokenPair,
    F32Finite,
    BF16Boundary,
    BF16Checked,
    LogitScale,
    ScaleExact,
    SwiGLU,
    TailRoPEQK,
    TailRoPEExact,
    SharedAttention,
    IndexerScore,
};

struct Spec {
    bool boundedRead;
    bool hasShape;
    int nbuf;
    uint32_t pcsize;
    bool needsFloatControls;
    bool needsABI;
    bool gridABI;
    const char* refusal;
};

struct Admission {
    bool admitted;
    bool publishGrid;
};

inline Spec specFor(Module module) {
    switch (module) {
    case Module::Generic: return Spec{false, false, 0, 0, false, false, false, nullptr};
    case Module::BoundedOnly: return Spec{true, false, 0, 0, false, false, false, nullptr};
    case Module::Q3TokenPanel: return Spec{false, false, 0, 0, false, false, true, nullptr};
    case Module::Q2TokenPanel: return Spec{false, false, 0, 0, false, false, true, nullptr};
    case Module::RoutedSwiGLUPanelRow: return Spec{false, true, 4, 16, false, true, false, nullptr};
    case Module::RoutedDownPanelRow: return Spec{false, true, 3, 12, false, true, false, nullptr};
    case Module::IndexScaleBF16: return Spec{true, true, 3, 8, true, true, false, nullptr};
    case Module::RoutedSwiGLUPanelChunk: return Spec{true, true, 4, 48, true, true, false, nullptr};
    case Module::RoutedDownPanelChunk: return Spec{false, true, 3, 16, false, true, false, nullptr};
    case Module::Q2KTokenPair: return Spec{true, true, 5, 12, true, true, false, nullptr};
    case Module::F32Finite: return Spec{true, true, 2, 8, false, true, false, nullptr};
    case Module::BF16Boundary: return Spec{true, true, 2, 4, false, true, false, "fak-vulkan: incompatible integer BF16 boundary module"};
    case Module::BF16Checked: return Spec{true, true, 3, 8, false, true, false, "fak-vulkan: incompatible checked BF16 module"};
    case Module::LogitScale: return Spec{true, true, 2, 8, false, true, false, "fak-vulkan: incompatible exact logit scale module"};
    case Module::ScaleExact: return Spec{true, true, 2, 8, true, true, false, "fak-vulkan: strict V4.1 scalar multiply module lacks admitted modes or selected-device controls"};
    case Module::SwiGLU: return Spec{false, false, 0, 0, false, true, false, "fak-vulkan: incompatible SwiGLU push-constant ABI"};
    case Module::TailRoPEQK: return Spec{true, true, 5, 12, false, true, false, "fak-vulkan: incompatible V4.1 tail RoPE module"};
    case Module::TailRoPEExact: return Spec{true, true, 5, 12, true, true, false, "fak-vulkan: strict V4.1 tail RoPE module lacks admitted modes or selected-device controls"};
    case Module::SharedAttention: return Spec{true, true, 5, 24, false, true, false, "fak-vulkan: incompatible V4.1 shared attention module"};
    case Module::IndexerScore: return Spec{true, true, 4, 12, false, true, false, "fak-vulkan: incompatible V4.1 indexer score module"};
    }
    return Spec{false, false, 0, 0, false, false, false, nullptr};
}

inline Admission admit(const Spec& spec, int nbuf, uint32_t pcsize, bool floatControls, int abi) {
    Admission out{false, false};
    if (spec.gridABI) {
        out.admitted = abi >= 0;
        out.publishGrid = abi == 1;
        return out;
    }
    if (spec.hasShape && (nbuf != spec.nbuf || pcsize != spec.pcsize)) return out;
    if (spec.needsFloatControls && !floatControls) return out;
    if (spec.needsABI && abi != 1) return out;
    out.admitted = true;
    return out;
}

inline bool publishesGrid(const Admission& admission, bool pipelineBuilt) {
    return pipelineBuilt && admission.admitted && admission.publishGrid;
}

}

#endif
