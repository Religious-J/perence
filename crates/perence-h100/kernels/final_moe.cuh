#pragma once

namespace hopper {

// The last attention writes the full KV/index history. Its following experts have
// no state, and DFlash2 taps stop at layer 36. Only keep rows consumed by readout
// or prefix saving. Leave packed prompts, verification and full-logit calls alone.
constexpr int first_expert_row(int layer,int batch,int len,int tail,int outputs,int mode) {
    if(layer!=39 || batch!=1 || len<=8 || tail || outputs>1 || (mode&8)) return 0;
    return outputs || (mode&16) ? len-1 : len;
}

}
