.NOTPARALLEL:
ROOT ?= $(HOME)/.cache/q4xe
LLAMA := $(ROOT)/slingshot_llama
BIN := $(LLAMA)/build/bin
XE := $(ROOT)/deepbuild/xe
OUT ?= $(ROOT)/slingshot_lab_build
CXXFLAGS := -std=c++17 -O2 -mavx2 -Wall -Wextra
CPPFLAGS := -I$(LLAMA)/common -I$(LLAMA)/include -I$(LLAMA)/src -I$(LLAMA)/ggml/include -I$(LLAMA)/vendor

.PHONY: all test shader
all: $(OUT)/xe_chat $(OUT)/tiny_predict
$(OUT):
	mkdir -p $@
$(OUT)/tiny_predict: tiny_predict.cpp tiny_draft.hpp | $(OUT)
	$(CXX) $(CXXFLAGS) $< -o $@
$(OUT)/xe_chat: xe_chat.cpp policy.hpp argmax.hpp tiny_draft.hpp tiny_draft_v3.hpp $(BIN)/libllama-common.so $(XE)/libggml-vulkan.so | $(OUT)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< -o $@ -L$(BIN) -L$(XE) -Wl,-rpath,$(BIN):$(XE) -lggml-vulkan -lllama-common -lllama -lggml -lggml-base
$(OUT)/test_argmax: test_argmax.cpp argmax.hpp | $(OUT)
	$(CXX) $(CXXFLAGS) $< -o $@
$(OUT)/test_policy: test_policy.cpp policy.hpp | $(OUT)
	$(CXX) $(CXXFLAGS) $< -o $@
$(OUT)/test_switches: test_switches.cpp policy.hpp | $(OUT)
	$(CXX) $(CXXFLAGS) $< -o $@
$(OUT)/test_tiny_draft: test_tiny_draft.cpp tiny_draft.hpp | $(OUT)
	$(CXX) $(CXXFLAGS) $< -o $@
test: $(OUT)/test_argmax $(OUT)/test_policy $(OUT)/test_switches $(OUT)/test_tiny_draft
	$(OUT)/test_argmax
	$(OUT)/test_policy
	$(OUT)/test_switches
	$(OUT)/test_tiny_draft
	PYTHONPATH=.. python3 -B -m unittest discover -s . -p 'test_*.py'
shader:
	bash projection/check_q4_ver_v3_w6.sh
