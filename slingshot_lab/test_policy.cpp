#include "policy.hpp"
#include <cassert>
#include <vector>
using namespace slingshot;
int main() {
    for (int w=1; w<=8; ++w) {
        for (int offset=0; offset<w; ++offset) {
            for (int end : {0,1,2}) {
                std::vector<int> draft(w-1, 7);
                if (end == 2 && offset < w-1) draft[offset] = 0;
                int calls=0;
                auto d = verify(draft, [&](int i) {
                    assert(i == calls++);
                    return i < offset ? 7 : end ? 0 : 9;
                }, [](int t) { return t == 0; });
                assert(calls == offset+1 && d.keep() == calls && d.visible() == offset + !end);
                assert(d.stop == bool(end) && d.bonus == (end ? 0 : 9));
            }
        }
    }
    WidthPolicy slow(6, 90), fast(6,90);
    for (int i=0; i<32; ++i) {
        int w = slow.choose(100);
        assert(w == (i < 16 ? 4 : 3));
        slow.observe(w,1,180);
        w = fast.choose(100);
        fast.observe(w,w,180);
    }
    assert(slow.choose(100)==1 && fast.choose(100)==6);
    assert(fast.choose(2)==2 && fast.choose(1)==1);
    for (int i=0; i<32; ++i) fast.observe(2,1,500);
    assert(fast.choose(10)==6);
    for (double ms : {0., -1., double(NAN)}) {
        try { WidthPolicy invalid(4,ms); assert(false); }
        catch (const std::invalid_argument &) {}
    }
}
