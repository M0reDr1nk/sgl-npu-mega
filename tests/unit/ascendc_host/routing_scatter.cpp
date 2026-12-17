#include "moe_init_routing.h"
#include "dsa_masked_scatter.h"

#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT
#endif

extern "C" EXPORT void route(uint64_t *args, mk::operators::MoeInitRoutingTilingData *tiling)
{
    // Reverse lane order to catch accidental inter-lane dependencies in the model.
    for (uint16_t lane = tiling->blocks; lane-- > 0;) {
        KernelMoeInitRouting kernel;
        kernel.Init(reinterpret_cast<GM_ADDR>(args[0]), reinterpret_cast<GM_ADDR>(args[1]),
                    reinterpret_cast<GM_ADDR>(args[2]), reinterpret_cast<GM_ADDR>(args[3]),
                    reinterpret_cast<GM_ADDR>(args[4]), reinterpret_cast<GM_ADDR>(args[5]),
                    reinterpret_cast<GM_ADDR>(args[6]), tiling, lane, tiling->blocks);
        kernel.Process();
    }
}

extern "C" EXPORT void scatter(uint64_t *args, mk::operators::DsaMaskedScatterTiling *tiling, uint16_t lanes)
{
    for (uint16_t lane = lanes; lane-- > 0;) {
        if (tiling->indexBytes == 8) {
            mk::operators::dsa::Scatter<int64_t>(args, tiling, lane, lanes);
        } else {
            mk::operators::dsa::Scatter<int32_t>(args, tiling, lane, lanes);
        }
    }
}
