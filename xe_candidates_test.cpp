#include "xe_candidates.hpp"
#include <random>
#include <stdexcept>

static void check(bool ok) {
    if (!ok) throw std::runtime_error("candidate comparison failed");
}

int main() {
    std::mt19937 rng(42);
    std::vector<llama_token_data> compact;
    for (int n : {2048, 2083, 248320}) {
        std::vector<float> x(n);
        for (int mode : {0,1,2}) {
            for (auto &v : x) v = mode == 0 ? float(rng()) : mode == 1 ? float(rng()%16) : 0;
            if (mode == 0) x.back() = 1e12f;
            x[0] = -INFINITY;
            check(xe_argmax(x.data(),n) == std::max_element(x.begin(),x.end()) - x.begin());
            for (int k : {1,16,128}) {
                check(xe_top_candidates(x.data(),n,k,compact));
                std::vector<llama_token_data> ref(n);
                for (int i=0;i<n;++i) ref[i] = {i,x[i],0};
                for (auto * v : {&ref,&compact})
                    std::partial_sort(v->begin(),v->begin()+k,v->end(),
                        [](auto a, auto b){ return a.logit > b.logit; });
                for (int i=0;i<k;++i) check(ref[i].id == compact[i].id);
            }
        }
        for (int i : {0,n-9,n-1}) {
            x[i] = NAN;
            check(xe_argmax(x.data(),n) == -1 && !xe_top_candidates(x.data(),n,16,compact));
            x[i] = 0;
        }
        x.back() = INFINITY;
        check(xe_argmax(x.data(),n) == -1);
        for (int k : {0,129}) check(!xe_top_candidates(x.data(),n,k,compact));
    }
}
