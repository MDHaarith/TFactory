import {decodeIQ2} from "./iq2.js";

export const palette = {memory: "#65cfef", compute: "#ae9bff", control: "#f0bb79", output: "#6de0ab", disabled: "#858ba1", reject: "#fa8e9d"};

export const intel = ["Intel Xe-LP architecture guide", "https://www.intel.com/content/www/us/en/docs/oneapi/optimization-guide-gpu/2025-0/intel-xe-gpu-architecture.html"];
const sku = ["Intel Core i5-1155G7 specifications", "https://www.intel.com/content/www/us/en/products/sku/217185/intel-core-i51155g7-processor-8m-cache-up-to-4-50-ghz/specifications.html"];
const topology = ["Local i915 topology query: slice 0, DSS mask 0x1f; 16, 16, 16, 16, 16, 0 EUs"];
const qwen = ["llama.cpp: src/models/qwen4exp.cpp and local GGUF metadata"];
const runner = ["main.cpp, batch.hpp and model.hpp: tokenize, submit, read logits, feed token back"];
const profiles = ["TEST_LOG.md: reference machine and sustained GPU bandwidth tests"];
const ggml = ["llama.cpp: ggml/src/ggml-quants.c and ggml-common.h"];

export const modes = [
  {id: "overview", title: "System overview", icon: "M3 3h7v7H3zM14 3h7v7h-7zM3 14h7v7H3zM14 14h7v7h-7z", summary: "Follow a token across storage, shared memory, the Iris Xe, and back to the inference runtime.", tag: "END-TO-END DATAFLOW"},
  {id: "gpu", title: "GPU architecture", icon: "M6 6h12v12H6zM9 9h6v6H9zM9 3v3m6-3v3M9 18v3m6-3v3M3 9h3m-3 6h3m12-6h3m-3 6h3", summary: "Drill into the physical slice, dual subslices, execution units, and one packed integer instruction.", tag: "XE-LP / TIGER LAKE"},
  {id: "memory", title: "Memory architecture", icon: "M3 7h18v10H3zM7 10h2v4H7zM11 10h2v4h-2zM15 10h2v4h-2zM7 17v3m5-3v3m5-3v3", summary: "Trace file-backed weights and activations through DDR4, the GPU cache, SLM and registers.", tag: "UNIFIED MEMORY"},
  {id: "token", title: "Single-token execution", icon: "M4 5h8M4 10h16M4 15h10m4 0 3 3-3 3m-5-3h8", summary: "Open every stage of a Qwen4 forward pass, from token IDs to the next generated piece of text.", tag: "QWEN4-35B-A3B"},
  {id: "moe", title: "MoE execution", icon: "M3 11h5l5-6h8M8 11l5 7h8M13 11h8M18 3v4m0 2v4m0 3v4", summary: "Inspect the 40-layer topology, route two example tokens, and see what expert reuse actually means.", tag: "256 EXPERTS / TOP 8"},
  {id: "mtp", title: "Speculative decoding", icon: "M3 5h6l4 6h8M3 19h6l4-8M17 7l4 4-4 4", summary: "Compare the serial target loop with a draft, batched verification, and rejection recovery.", tag: "QWEN3.5 MTP"},
  {id: "kernels", title: "Kernel execution", icon: "M8 5 2 12l6 7m8-14 6 7-6 7m-3-15-2 16", summary: "Compare individual Vulkan dispatches with TFactory’s shape-gated fusions, packing, and pruning.", tag: "SOURCE-VERIFIED PATHS"},
  {id: "quant", title: "Quantization lab", icon: "M4 6h5v5H4zM15 6h5v5h-5zM4 15h5v5H4zM15 15h5v5h-5zM9 8h6M6 11v4m11-4v4m-8 2h6", summary: "Inspect real bit fields and an IQ2 codebook, then step through integer accumulation and matrix tiles.", tag: "BITS → ARITHMETIC"},
];

export const box = (id, x, y, w, h, label, meta, tone = "compute", extra = {}) => ({id, x, y, w, h, label, meta, tone, ...extra});
export const wire = (from, to, tone = "compute", via = null, label = "") => ({from, to, tone, via, label});
export const phase = (name, title, description, active, flow = [], tone = "compute", formula = "", jump = null) =>
  ({name, title, description, active, flow, tone, formula, jump});
export const text = (x, y, value, tone = "muted", size = 11, anchor = "start") => ({type: "text", x, y, value, tone, size, anchor});
export const frame = (x, y, w, h, tone = "muted") => ({type: "frame", x, y, w, h, tone});
export const cell = (x, y, w, h, value, tone = "compute", extra = {}) => ({type: "cell", x, y, w, h, value, tone, ...extra});

export function overview(settings) {
  const scene = {
    title: "System dataflow", facts: [["CPU", "i5-1155G7 · 4C / 8T"], ["GPU", "Iris Xe GT2 · 80 EUs"], ["System RAM", "24 GB · DDR4-3200"], ["Model", "Qwen4-35B-A3B-Q2_K"], ["Compute API", "Vulkan · packed INT8 dot"]],
    sources: [sku, topology, profiles, qwen, runner],
    marks: [frame(34, 115, 710, 274), text(52, 137, "TIGER LAKE PACKAGE + SHARED DDR4", "muted", 10), text(750, 418, "QWEN4 DECODE PATH", "muted", 9, "end")],
    nodes: [
      box("disk", 65, 38, 180, 57, "NVMe storage", "GGUF model shards", "memory", {glyph: "◫", jump: ["memory"]}),
      box("input", 527, 38, 186, 57, "User input", "Prompt + chat template", "control", {glyph: "⌘", jump: ["token"]}),
      box("mmap", 65, 166, 180, 65, "Mapped GGUF", "File-backed weight pages", "memory", {glyph: "▤"}),
      box("ram", 299, 166, 181, 65, "Shared DDR4", "8 + 16 GB · UMA", "memory", {glyph: "▥", jump: ["memory"]}),
      box("cpu", 527, 166, 186, 65, "Core i5 host", "Tokenize · submit · sample", "control", {glyph: "⌘"}),
      box("weights", 65, 297, 180, 65, "GPU weight path", "Packed blocks → registers", "memory", {glyph: "↳"}),
      box("gpu", 299, 297, 181, 65, "Iris Xe compute", "40-block model graph", "compute", {glyph: "▦", jump: ["gpu"]}),
      box("output", 527, 297, 186, 65, "Generated token", "Read logits · emit piece", "output", {glyph: "↗"}),
    ],
    links: [
      wire("disk", "mmap", "memory", null, "page in on miss"), wire("mmap", "ram", "memory"), wire("ram", "weights", "memory", [[390, 261], [155, 261]]),
      wire("input", "cpu", "control", null, "text → token IDs"), wire("weights", "gpu", "memory"),
      wire("cpu", "gpu", "control", [[620, 262], [389, 262]]), wire("gpu", "output", "output"), wire("output", "cpu", "output"),
    ],
    steps: [
      phase("Map weights", "Map the model files", "The runtime maps the GGUF shards into its address space. An absent file page may be read from NVMe; a resident page can be reused without another disk read. Vulkan tensor placement is decided separately.", ["disk", "mmap", "ram"], [["disk", "mmap"], ["mmap", "ram"]], "memory", "GGUF file → page cache → tensor access", ["memory"]),
      phase("Tokenize", "Build the input batch", "The host applies the chat template and tokenizes text. llama.cpp receives token IDs, sequence positions and output requests; the GPU does not tokenize the prompt.", ["input", "cpu"], [["input", "cpu"]], "control", "text → token IDs + position + sequence", ["token"]),
      phase("Fetch", "Read packed weights", "Packed weight blocks are read from GPU-visible memory into the cache and registers. On this integrated GPU, CPU and GPU ultimately share DDR4 rather than using separate VRAM.", ["ram", "weights", "gpu"], [["ram", "weights"], ["weights", "gpu"]], "memory", "UMA: CPU and GPU share physical DDR4", ["memory"]),
      phase("Compute", "Execute the model graph", "The host schedules Vulkan work; GPU subgroups run projections, Gated DeltaNet or sparse attention, expert operations and the output head. These are many dispatches, with fusions where their graph and shape guards match.", ["cpu", "weights", "gpu"], [["cpu", "gpu"], ["weights", "gpu"]], "compute", "30 recurrent + 10 sparse-attention blocks", ["kernels"]),
      phase("Emit token", "Pick a token and feed it back", "The sampler selects from logits and the runtime emits the decoded token piece. The next step consumes that token and reuses its recurrent state and cached attention history.", ["gpu", "output", "cpu"], [["gpu", "output"], ["output", "cpu"]], "output", "greedy: token = argmax(logits)", ["token", "Sampling"]),
    ],
  };
  if (!settings.compact) return scene;
  const positions = [[24, 30], [224, 30], [24, 139], [24, 234], [224, 139], [24, 327], [224, 327], [224, 431]];
  return {...scene, view: {w: 420, h: 522}, marks: [
    frame(12, 105, 396, 302), text(25, 123, "TIGER LAKE + SHARED DDR4", "muted", 10),
  ], nodes: scene.nodes.map((node, i) => ({...node, x: positions[i][0], y: positions[i][1], w: 172, h: 62})),
  links: [
    wire("disk", "mmap", "memory"), wire("input", "cpu", "control"),
    wire("mmap", "ram", "memory"), wire("ram", "weights", "memory"),
    wire("weights", "gpu", "memory"), wire("cpu", "gpu", "control"), wire("gpu", "output", "output"),
    wire("output", "cpu", "output", [[412, 462], [412, 170]]),
  ]};
}

export const gpuTabs = ["Slice", "Dual subslice", "Execution unit", "DP4A"];

export function gpu(settings) {
  const {tab, dss, eu} = settings;
  const common = {title: "Iris Xe · slice 0", facts: [["Enabled EUs", "80 of 96 slots"], ["Physical DSS", "5 enabled / 1 disabled"], ["Vulkan subgroup", "8–32 · default 32"], ["ISA arithmetic", "SIMD8 · DP4A"], ["Matrix engines", "No XMX"]], sources: [topology, intel, sku]};
  if (tab === "DP4A") return arithmetic(settings);
  if (tab === "Slice") {
    const nodes = [box("dispatch", 272, 28, 236, 54, "GPU command streamer", "Vulkan compute dispatch", "control")];
    const links = [];
    const marks = [frame(45, 99, 690, 299), text(62, 121, "SLICE 0 · VERIFIED DSS ENABLE MASK 0x1F", "muted", 10)];
    for (let i = 0; i < 6; i++) {
      const x = 63 + (i % 3) * 222;
      const y = 138 + Math.floor(i / 3) * 124;
      const enabled = i < 5;
      nodes.push(box(`d${i}`, x, y, 210, 110, `DSS ${i}`, enabled ? "16 enabled EUs" : "Fused off · 0 enabled", enabled ? "compute" : "disabled",
        {top: true, action: ["dss", i]}));
      for (let j = 0; j < 16; j++) {
        marks.push(cell(x + 13 + j % 8 * 23, y + 53 + Math.floor(j / 8) * 23, 20, 18, `${i * 16 + j}`,
          enabled ? "compute" : "disabled", {action: ["eu", i, j], group: `d${i}`, inactive: !enabled}));
      }
    }
    links.push(wire("dispatch", "d1", "control"));
    nodes.push(box("cache", 287, 402, 206, 34, "Graphics cache / fabric", "", "memory", {small: true, jump: ["memory"]}));
    links.push(wire("d4", "cache", "memory"));
    return {...common, nodes, marks, links, steps: [
      phase("Dispatch", "Schedule work-groups", "The command streamer submits compute work. Vulkan work-groups contain work-items; resident hardware threads and subgroups execute their instructions. Placement below is illustrative, not a trace of the driver’s scheduler.", ["dispatch", "d1"], [["dispatch", "d1"]], "control", "dispatch → work-group → subgroup", ["gpu", "Dual subslice"]),
      phase("Select DSS", "Five active dual subslices", "The i915 topology query exposed five enabled DSSs, each containing 16 EUs. DSS 5 is disabled by the hardware configuration, not idling. Select a DSS or any EU to inspect it.", ["d0", "d1", "d2", "d3", "d4"], [], "compute", "5 × 16 = 80 enabled EUs"),
      phase("Access cache", "Access the graphics fabric", "Loads and stores from the EUs use the graphics memory hierarchy. Resident data can be reused without fetching it again from DDR4.", ["d4", "cache"], [["d4", "cache"]], "memory", "", ["memory"]),
    ]};
  }
  if (tab === "Dual subslice") {
    const enabled = dss < 5;
    const marks = [frame(168, 105, 444, 266), text(184, 126, `DSS ${dss} · ${enabled ? "16 ENABLED EU SLOTS" : "FUSED OFF · NO WORK CAN BE SCHEDULED"}`, "muted", 11)];
    for (let i = 0; i < 16; i++) marks.push(cell(193 + i % 8 * 49, 165 + Math.floor(i / 8) * 57, 42, 42, `EU${i}`, enabled ? "compute" : "disabled", {action: ["eu", dss, i], group: "array", inactive: !enabled}));
    return {...common, title: `Dual subslice ${dss}`,
      marks, nodes: [
        box("group", 265, 24, 250, 62, "Work-group", "Example: local size 64", "control"),
        box("icache", 14, 162, 143, 65, "Instruction cache", "Shader instructions", "memory"),
        box("array", 193, 282, 389, 59, "EU array · local thread dispatcher", "4 × SIMD16 logical subgroups (example)", enabled ? "compute" : "disabled"),
        box("slm", 625, 162, 141, 65, "Shared local memory", "128 KiB on a DSS", "memory"),
        box("fabric", 287, 390, 206, 42, "Dataport / GPU cache", "Read + write", "memory", {small: true}),
      ],
      links: [wire("group", "array", "control", [[390, 143], [178, 143], [178, 311]]), wire("icache", "array", "memory", [[86, 258], [229, 258]]), wire("array", "slm", "memory", [[697, 312]]), wire("array", "fabric", "memory")],
      steps: enabled ? [
        phase("Group", "Assign subgroups", "A local size of 64 with subgroup size 16 gives four logical subgroups. Xe-LP can pair two EUs for SIMD16 execution. The drawing does not imply a fixed physical mapping of subgroup IDs.", ["group", "array"], [["group", "array"]], "control", "64 work-items ÷ 16 = 4 subgroups"),
        phase("Issue", "Fetch a shader instruction", "The local dispatcher schedules resident threads from the work-group. The instruction cache supplies the instruction stream; each SIMD lane operates on different data.", ["icache", "array"], [["icache", "array"]], "compute", "", ["gpu", "Execution unit"]),
        phase("Share", "Exchange data through SLM", "Work-items in a work-group may exchange intermediate values through shared local memory and synchronize at a barrier. This device reports a Vulkan limit of 48 KiB per work-group, separate from the physical DSS SLM capacity.", ["array", "slm"], [["array", "slm"]], "memory"),
        phase("Write", "Store the work-group result", "The shader writes the output buffer through the cache and data port so the next dispatch can consume it.", ["array", "fabric"], [["array", "fabric"]], "memory"),
      ] : [phase("Disabled", "This DSS is fused off", "The verified i915 mask reports no enabled EUs here. The numbered positions represent unavailable slots; there is no dispatch, register, or live activity to visualize for this DSS.", [], [], "disabled")],
    };
  }
  const enabled = dss < 5;
  return {...common, title: `DSS ${dss} · EU ${eu}`,
    marks: [frame(47, 29, 686, 387), text(63, 51, "EXECUTION UNIT · REGISTER AND SIMD MODEL", "muted", 11),
      ...Array.from({length: 7}, (_, i) => cell(71, 84 + i * 35, 125, 26, `Thread context ${i}`, enabled ? "control" : "disabled", {group: i === 0 ? "thread" : ""})),
      ...Array.from({length: 8}, (_, i) => cell(273 + i * 54, 223, 46, 36, `Lane ${i}`, enabled ? "compute" : "disabled", {group: "alu"})),
      ...Array.from({length: 2}, (_, i) => cell(273 + i * 54, 345, 46, 30, `Math ${i}`, enabled ? "compute" : "disabled"))],
    nodes: [
      box("thread", 71, 345, 125, 45, "Scoreboard", "Select ready context", "control", {small: true}),
      box("grf", 273, 84, 424, 58, "General register file", "128 × 32 B per architectural thread", "memory"),
      box("alu", 273, 168, 424, 45, "SIMD8 FP / INT pipeline", "One vector instruction, eight lane positions", "compute", {small: true}),
      box("write", 273, 280, 424, 48, "Write back destination register", "Eight lane results", "output", {small: true}),
    ].map(node => enabled ? node : {...node, tone: "disabled"}),
    links: enabled ? [wire("thread", "grf", "control", [[224, 367], [224, 113]]), wire("grf", "alu", "memory"), wire("alu", "write", "output", [[708, 190], [708, 303]])] : [],
    steps: enabled ? [
      phase("Issue", "Issue from a ready thread", "An EU supports seven architectural hardware-thread contexts. The scheduler can issue a ready thread while another stalls. Threads own registers; they are not seven extra arithmetic units.", ["thread", "grf"], [["thread", "grf"]], "control"),
      phase("Operands", "Read vector registers", "A GRF is 32 bytes wide: enough for eight 32-bit lane operands or a packed sequence of bytes. The instruction and execution mask decide which lanes are active.", ["grf", "alu"], [["grf", "alu"]], "memory", "128 × 32 B = 4 KiB/thread"),
      phase("Execute", "Run an integer or floating-point vector operation", "The main pipeline is eight lanes wide. A separate two-lane extended-math ALU handles extended math operations. In DP4A, each active lane operates on two packed four-byte operands and an INT32 accumulator.", ["alu"], [], "compute", "lane result = acc + Σ(a[i] × b[i])", ["gpu", "DP4A"]),
      phase("Writeback", "Write back results", "Each active lane writes its result to the destination register. A later instruction can consume that register without a round trip to DDR4.", ["alu", "write"], [["alu", "write"]], "output"),
    ] : [phase("Disabled", "This EU slot is unavailable", "This is a position within disabled DSS 5. No execution is possible; the blocks show the structure of an enabled EU only.", [], [], "disabled")],
  };
}

export const memoryTabs = ["Page miss", "Page hit", "GPU cache hit", "Work-group reuse"];
export function memory(settings) {
  const {tab} = settings;
  const miss = tab === "Page miss";
  const reuse = tab === "Work-group reuse";
  const cacheHit = tab === "GPU cache hit";
  const stages = reuse ? [
    phase("Tile", "Load a tile into on-chip storage", "A tiled shader can load a weight or activation tile into SLM once per work-group. SLM is explicitly managed by the shader; other kernels can read directly into registers.", ["cache", "slm"], [["cache", "slm"]], "memory"),
    phase("Barrier", "Make the tile visible to peers", "A work-group barrier coordinates consumers of the shared tile. Only work-items within the group can rely on this synchronization.", ["slm", "registers"], [["slm", "registers"]], "control"),
    phase("Reuse", "Reuse the tile for multiple products", "Multiple work-items or token columns can consume the tile without each loading it again from DDR4. Reuse depends on the kernel layout and routing, not merely on choosing mmap.", ["slm", "registers", "alu"], [["slm", "registers"], ["registers", "alu"]], "compute", "", ["quant", "GEMM"]),
  ] : cacheHit ? [
    phase("Request", "Request a previously loaded weight line", "An EU issues another read for a cache line used earlier. The cache checks its resident tags. A GPU cache hit and a Linux file-page hit are different events.", ["cache"], [], "memory"),
    phase("Hit", "Return the line without a DDR4 fetch", "For this example, the line is already in the graphics cache. The registers receive packed bytes without another transfer from system DDR4 or NVMe.", ["cache", "registers"], [["cache", "registers"]], "memory"),
    phase("Consume", "Unpack the cached bytes", "The shader extracts quant values and scales in the registers, then feeds the packed integer datapath. Reuse varies by kernel and available cache; it is not guaranteed for a whole model.", ["registers", "alu"], [["registers", "alu"]], "compute", "", ["quant", "Q6_K"]),
  ] : [
    phase(miss ? "Page fault" : "Page hit", miss ? "Fault in a missing page" : "Reuse a resident file page",
      miss ? "A first access to a nonresident mapped page may fault. Linux makes the data available from NVMe via the page cache. This does not mean every decode step reads the model from SSD." : "A mapped file page is already resident in system RAM. Resolve the access without an NVMe read, then access or transfer the buffer using the selected backend placement.",
      miss ? ["disk", "map"] : ["map", "dram"], miss ? [["disk", "map"]] : [["map", "dram"]], "memory"),
    phase("DDR4", "Read shared system memory", "With an 8 GB and a 16 GB SO-DIMM, 16 GB of the addressable capacity can be interleaved across both channels; the remaining 8 GB is on one channel. The picture does not identify the physical addresses of any tensor.", ["map", "dram", "a", "b"], [["map", "dram"], ["dram", "a"], ["dram", "b"]], "memory", "16 GB interleaved + 8 GB single-channel"),
    phase("Cache miss", "Fetch an absent graphics cache line", "Here the graphics cache misses and requests a line from the memory hierarchy. This is independent of whether the file page was resident. A Vulkan device buffer on this UMA machine still uses system memory.", ["dram", "cache"], [["dram", "cache"]], "memory", "", ["memory", "GPU cache hit"]),
    phase("Registers", "Load registers for arithmetic", "A shader unpacks weight blocks and reads activations into GRFs. Some kernels stage tiles through SLM; direct-unpack kernels need not take that path.", ["cache", "registers", "alu"], [["cache", "registers"], ["registers", "alu"]], "compute", "", ["quant", "DP4A"]),
  ];
  return {
    title: "Storage and on-chip hierarchy", facts: [["NVMe", "WD Green SN350"], ["System RAM", "8 GB + 16 GB"], ["Measured GPU read", "41.7 GB/s · prior benchmark"], ["CPU shared LLC", "8 MiB Intel Smart Cache"], ["Physical SLM", "128 KiB / DSS"], ["Vulkan SLM limit", "48 KiB / work-group"]],
    sources: [["Local lsblk: WD Green SN350, NVMe"], profiles, sku, intel, runner],
    marks: [frame(22, 103, 736, 309), text(37, 123, "UMA / SAME SYSTEM DDR4", "muted", 10), text(742, 431, "SLM IS OPTIONAL · NOT A CACHE", "muted", 9, "end")],
    nodes: [
      box("disk", 44, 25, 178, 55, "NVMe SSD", "GGUF shards", "memory"),
      box("map", 44, 157, 178, 59, "File-backed mapping", "Page table + OS page cache", "control"),
      box("dram", 276, 157, 221, 59, "DDR4 memory controller", "Shared CPU / GPU physical RAM", "memory"),
      box("a", 254, 260, 126, 53, "Channel A", "8 GB SO-DIMM", "memory", {small: true}),
      box("b", 390, 260, 126, 53, "Channel B", "16 GB SO-DIMM", "memory", {small: true}),
      box("cpu", 44, 260, 178, 53, "CPU cores + LLC", "Host tensor access", "control"),
      box("cache", 544, 157, 190, 59, "Graphics cache", "Cache lines / reuse", "memory"),
      box("slm", 544, 260, 190, 53, "Shared local memory", "Explicit shader tile", "memory", {small: true}),
      box("registers", 544, 344, 190, 51, "Register file", "Packed bytes + accumulators", "memory", {small: true}),
      box("alu", 276, 344, 221, 51, "SIMD compute", "Dequantize · multiply · accumulate", "compute", {small: true}),
    ],
    links: [wire("disk", "map", "memory"), wire("map", "dram", "memory"), wire("dram", "cache", "memory"),
      wire("dram", "a", "memory"), wire("dram", "b", "memory"), wire("map", "cpu", "control"),
      wire("cache", "slm", "memory"), wire("slm", "registers", "memory"),
      wire("cache", "registers", "memory", [[744, 185], [744, 369]]), wire("registers", "alu", "compute")],
    steps: stages,
  };
}

export const tokenTabs = ["Pipeline", "Tokenization", "Embedding", "Model layers", "Gated DeltaNet", "Sparse attention", "Expert computation", "LM head", "Sampling", "Emission"];
const tokenStages = [
  ["Tokenization", "Text → integer IDs", "The chat template adds role and generation markers. The tokenizer encodes the templated text into IDs and the host assigns positions. Pieces can be parts of words and include whitespace.", "control", "template(prompt) → tokenize → IDs + positions",
    [["Text bytes", "UTF-8 chat input"], ["Chat template", "Role / generation markers"], ["BPE vocabulary", "Merge known pieces"], ["Token batch", "IDs · positions · output masks"]]],
  ["Embedding", "Gather one embedding row", "For each input token the model gathers one 2,048-element embedding. At layer 1, the separate PLE path hashes recent IDs into bigram/trigram table rows and injects the resulting features. Neither operation scans its whole table.", "memory", "embedding[token_id] → 2,048 channels",
    [["Token ID", "One row index"], ["Embedding table", "Gather rather than GEMV"], ["PLE lookups", "16 hashed n-gram rows"], ["Residual streams", "Four × 2,048 channels"]]],
  ["Model layers", "Route through the hybrid stack", "The 40 blocks follow a three-recurrent / one-sparse-attention pattern. Each sequences a mixer and MoE. Hyper-connections gather and scatter four residual streams around those sublayers.", "compute", "[GDN → GDN → GDN → QSA] × 10",
    [["Residuals", "Four persistent streams"], ["Mix and normalize", "Learned stream gates"], ["Sequence mixer", "GDN or sparse attention"], ["MoE + scatter", "Expert output into streams"]]],
  ["Gated DeltaNet", "Read and update recurrent state", "A projected input supplies Q, K, V and output gate Z. A causal short convolution mixes recent projected values. The gated delta rule decays the state and writes a key/value correction; the query reads an output. The recurrent state does not grow with context length.", "compute", "decay → predict from state → correct with k,v → read with q",
    [["Project Q/K/V/Z", "2,048 → 12,288 packed"], ["Causal conv + SiLU", "Rolling history, normalized Q/K"], ["Delta update", "Decay + key/value correction"], ["Gated readout", "Normalize · gate · project"]]],
  ["Sparse attention", "Read selected cached positions", "QSA uses an indexer to select cached positions when sparse selection applies. Selected K/V rows feed scaled dot-product attention. The scored values are normalized and combined; new K/V rows are retained for later tokens.", "compute", "softmax(Q Kᵀ / √256) × V",
    [["Project Q/K/V", "16 Q heads / 2 KV heads"], ["Apply RoPE", "Position-dependent Q/K"], ["Index cached rows", "Query-dependent selection"], ["Attention readout", "Softmax · V · gated output"]]],
  ["Expert computation", "Execute the selected expert FFNs", "The router scores 256 routed experts and selects eight per token at this layer. Each selected expert uses SwiGLU, and a separately gated shared expert contributes alongside the weighted routed sum.", "compute", "down(SiLU(gate(x)) ⊙ up(x))",
    [["Router softmax", "256 scores"], ["Top eight", "Per-token expert IDs"], ["SwiGLU experts", "2,048 → 512 → 2,048"], ["Weighted merge", "Eight routed + one shared"]]],
  ["LM head", "Project to all vocabulary logits", "The final stream mixer produces a 2,048-element vector. The Q6_K output head computes a score for every one of 248,320 vocabulary tokens. The specialized TFactory path unpacks in registers for the matching single-column shape.", "compute", "logits = W_output × h · [248,320 × 2,048]",
    [["Final stream mix", "Four streams → one"], ["Q6_K blocks", "Load packed weights"], ["Dot products", "Accumulate one score per row"], ["Full logits", "248,320 vocabulary scores"]]],
  ["Sampling", "Choose from the score vector", "Greedy decoding takes the maximum without computing a softmax. A configured stochastic sampler can apply penalties, temperature and filters to draw a token. The example uses greedy decoding.", "control", "argmax(logits) → next token ID",
    [["Logits", "All vocabulary scores"], ["Sampler rules", "Greedy or configured chain"], ["Choose token ID", "Greedy = highest score"], ["Detokenize", "Vocabulary ID → byte piece"]]],
  ["Emission", "Append the piece and continue", "The runtime returns generated bytes to the caller. It feeds the selected ID into the next decode step, keeping both the recurrent state and existing attention cache. EOS or configured limits stop generation.", "output", "emit(piece); next input = selected token",
    [["Token ID", "Chosen by sampler"], ["Output bytes", "Append piece to stream"], ["Cache + state", "Retain accepted history"], ["Next decode", "Feed emitted token back"]]],
];
const stageDetails = {
  "Tokenization": ["The input starts as UTF-8 bytes.", "The template adds role markers and the assistant prefix.", "BPE combines byte pieces according to the vocabulary’s ranked merges.", "The resulting IDs move into a positioned batch, with logits requested only at selected positions."],
  "Embedding": ["Use the vocabulary ID as a row address.", "Gather and unpack the selected 2,048-value token row.", "At layer 1, the current and recent IDs feed eight bigram and eight trigram lookups.", "Embedding values seed four residual streams that travel through the blocks."],
  "Model layers": ["The block receives four persistent 2,048-channel residual streams.", "Learned hyper-connection gates combine normalized streams into the mixer input.", "This block uses either recurrence or indexed attention, as decided by its fixed layer type.", "Repeat the gather/scatter pattern around the MoE and pass all four streams onward."],
  "Gated DeltaNet": ["The packed projection supplies Q, K, V and Z; separate projections produce decay and update gates.", "A short depthwise causal convolution reads recent projections and applies SiLU. Q and K are normalized.", "The state decays and adds a key/value correction based on the error of the retrieved value.", "Query the state, normalize and gate the readout with Z, then project back to model width."],
  "Sparse attention": ["Project the current activation to query, key, value and query-output gate.", "Normalize Q/K and apply rotary position information before cache lookup.", "The QSA indexer scores pooled keys to guide selection; selected cache rows supply K/V to attention.", "Normalize the selected scores, blend the values, then apply the output gate and projection."],
  "Expert computation": ["Project 2,048 values to 256 router scores and normalize with softmax.", "Choose the top eight IDs and normalize the chosen routing weights.", "Each routed expert computes gate and up at width 512, then projects their gated product down to width 2,048.", "Scale routed outputs by their probabilities and add a separately sigmoid-gated shared expert."],
  "LM head": ["The final hyper-connection mixer produces one 2,048-value vector.", "Read Q6_K weight blocks and staged Q8_1 activations for the matching single-column path.", "Lanes compute scaled partial dots, then reduce across the subgroup to form each output row.", "The target output contains all 248,320 logits, not a proposal shortlist."],
  "Sampling": ["The selected output position supplies the target score vector.", "Greedy skips the final probability normalization. Sampling chains can transform logits according to configured rules.", "Choose the first maximum in vocabulary order for deterministic greedy ties.", "Look up the chosen token piece, preserving byte boundaries when streaming text."],
  "Emission": ["The selected token ID is the value that will be appended to model history.", "The decoded piece is delivered to the caller or chat stream.", "Keep the accepted recurrent state and K/V history, instead of rerunning the original prompt.", "Feed the token ID back as the newest input, unless EOS or an output limit ends generation."],
};

function linearScene(items, tone) {
  const nodes = items.map(([label, meta], i) => box(`p${i}`, 63 + i % 2 * 370, 74 + Math.floor(i / 2) * 213, 285, 72, label, meta,
    i === items.length - 1 ? "output" : i === 0 ? "control" : tone));
  return {nodes, links: [wire("p0", "p1", tone), wire("p1", "p2", tone, [[575, 220], [205, 220]]), wire("p2", "p3", "output")],
    marks: [frame(39, 44, 702, 350), text(53, 379, "EXPANDED INFERENCE STAGE", "muted", 10)]};
}

export function token(settings) {
  const common = {facts: [["Hidden width", "2,048"], ["Residual streams", "4"], ["Hybrid stack", "30 GDN + 10 QSA"], ["Expert FFN", "256 routed · top 8 + shared"], ["Output vocabulary", "248,320 IDs"]],
    sources: [qwen, runner, ["xe_qwen4.cmake, xe_qwen4.comp: shape-gated Q6_K head"]]};
  if (settings.tab !== "Pipeline") {
    const [label, , , tone, formula, items] = tokenStages.find(item => item[0] === settings.tab);
    const jump = label === "Expert computation" ? ["moe"] : label === "LM head" ? ["kernels", "LM head"] : null;
    return {...common, title: label, ...linearScene(items, tone), steps: items.map(([name], i) =>
      phase(name, name, stageDetails[label][i], i ? [`p${i - 1}`, `p${i}`] : ["p0"],
        i ? [[`p${i - 1}`, `p${i}`]] : [], tone, formula, jump || (i === 3 ? ["token", "Pipeline"] : null)))};
  }
  const positions = [[53, 67], [303, 67], [553, 67], [553, 182], [303, 182], [53, 182], [53, 297], [303, 297], [553, 297]];
  const nodes = tokenStages.map(([label, , , tone, , items], i) => box(`t${i}`, ...positions[i], 174, 62, label, items[0][1], tone,
    {step: i, glyph: `${i + 1}`}));
  const links = [
    wire("t0", "t1", "memory"), wire("t1", "t2"),
    wire("t2", "t3"), wire("t2", "t4", "compute", [[640, 150], [390, 150]]),
    wire("t3", "t5", "compute", [[640, 257], [140, 257]]), wire("t4", "t5"),
    wire("t5", "t6"), wire("t6", "t7", "control"), wire("t7", "t8", "output"),
  ];
  links.push(wire("t8", "t0", "output", [[745, 328], [745, 395], [31, 395], [31, 98]], "next step"));
  return {...common, title: "One token through the graph", nodes, links,
    marks: [text(53, 46, "INPUT AND EMBEDDING", "muted", 10), text(53, 163, "HYBRID BLOCK · REPEATED", "muted", 10), text(53, 276, "OUTPUT", "muted", 10), text(53, 419, "REUSE RECURRENT STATE AND KV HISTORY", "muted", 10)],
    steps: tokenStages.map(([label, title, description, tone, formula], i) =>
      phase(label, title, i === 3 || i === 4 ? `${description} The GDN and QSA diagrams are alternative block mixers, not two serial operations within one block.` : description,
        i ? [`t${i === 4 ? 2 : i - 1}`, `t${i}`] : ["t0"],
        i ? [[`t${i === 4 ? 2 : i - 1}`, `t${i}`]] : [], tone, formula, ["token", label])),
  };
}

export const moeTabs = ["Routing & reuse", "Placement & prefetch"];
const expertsA = [11, 34, 60, 76, 111, 150, 201, 242];
const expertsB = [11, 37, 60, 102, 111, 163, 201, 229];
export function moe(settings) {
  const layer = settings.layer;
  const kind = layer % 4 === 3 ? "QSA" : "GDN";
  const common = {facts: [["Model layers", "40 · GDN ×3 then QSA"], ["Routed experts", "256 per block"], ["Active per token", "8 + one shared"], ["Expert dimensions", "2,048 → 512 → 2,048"], ["Routing IDs shown", "Illustrative, not captured"]],
    title: `Block ${layer} / 39 · ${kind} + MoE`, sources: [qwen, ["xe_qwen4.cmake: routed Q2_K gate/up and Q3_K down; opt-in specialized kernels"], ["llama.cpp: llama-moe-cache.cpp (optional cache) and GGUF mmap placement"]]};
  if (settings.tab === "Placement & prefetch") {
    return {...common, nodes: [
      box("route", 277, 42, 226, 60, "Router / optional predictor", "Actual route decides correctness", "control"),
      box("map", 54, 160, 202, 62, "Mapped DDR4 expert banks", "Weights stay packed", "memory"),
      box("tier", 277, 160, 226, 62, "Optional cache / prefetch", "Illustrative alternate tier", "memory"),
      box("gpu", 525, 160, 202, 62, "GPU routed kernels", "Default: eight slots / projection", "compute"),
      box("cpu", 54, 306, 202, 62, "CPU expert placement", "Optional backend split", "control"),
      box("merge", 525, 306, 202, 62, "Weighted result", "Merge routed and shared", "output"),
    ], links: [wire("route", "tier", "control"), wire("route", "gpu", "control", [[626, 72]]), wire("map", "tier", "memory"),
      wire("tier", "gpu", "memory"), wire("map", "cpu", "memory"), wire("gpu", "merge", "output"),
      wire("cpu", "merge", "control")],
    marks: [frame(34, 24, 714, 366), text(54, 413, "CACHE / PREFETCH ARE OPTIONAL · NOT THE DEFAULT QWEN4 PATH", "muted", 10)],
    steps: [
      phase("Default", "Schedule the actual experts on Vulkan", "The default full-offload graph schedules the selected expert slots together per projection. The GGUF is mapped, but backend placement determines where each weight buffer is read.", ["route", "gpu", "merge"], [["route", "gpu"], ["gpu", "merge"]], "compute"),
      phase("Cache", "Distinguish a hit from a fill", "An optional expert cache can supply a resident expert on a hit. A miss needs a transfer or a fallback. The previous 1 GiB cache experiment on this machine was slower; it is not the default.", ["map", "tier", "gpu"], [["map", "tier"], ["tier", "gpu"]], "memory"),
      phase("Prefetch", "Overlap a predicted fetch with compute", "A predictor could request likely next-layer weights before routing finishes. Correctness still uses the actual route. Incorrect prefetches waste bandwidth. This is an educational projection; no Qwen4 learned expert predictor is enabled.", ["route", "map", "tier"], [["route", "tier"], ["map", "tier"]], "control"),
      phase("CPU split", "Assign some experts to a different backend", "When requested, expert weights and work can be placed on the CPU. Activations and results then cross scheduler boundaries; the CPU and iGPU still compete for DDR4 and package power.", ["map", "cpu", "merge"], [["map", "cpu"], ["cpu", "merge"]], "output"),
    ]};
  }
  const marks = [frame(223, 97, 348, 288), text(235, 116, "256 ROUTED EXPERTS · 16 × 16", "muted", 10),
    text(39, 28, "MODEL BLOCK SELECTOR", "muted", 9)];
  for (let i = 0; i < 40; i++) marks.push(cell(39 + i * 17.6, 36, 15, 24, i, i % 4 === 3 ? "memory" : "compute",
    {action: ["block", i], selected: i === layer, tiny: true}));
  for (let i = 0; i < 256; i++) marks.push(cell(237 + i % 16 * 20, 128 + Math.floor(i / 16) * 14.75, 16, 11, "", "compute",
    {expert: i, action: expertsA.includes(i) || expertsB.includes(i) ? ["expert", i] : null}));
  return {...common, marks, nodes: [
    box("token", 40, 128, 155, 56, "Token activation", "2,048 channels", "control"),
    box("router", 40, 227, 155, 57, "Router softmax", "Score all 256", "control"),
    box("bank", 238, 369, 317, 31, "Selected expert bank", "", "compute", {small: true}),
    box("shared", 595, 128, 155, 56, "Shared expert", "Separate sigmoid gate", "compute"),
    box("down", 595, 227, 155, 57, "Expert projections", "Gate / up → SiLU → down", "compute"),
    box("sum", 595, 322, 155, 56, "Weighted merge", "Routed + shared", "output"),
  ], links: [wire("token", "router", "control"), wire("router", "bank", "control", [[117, 384]]),
    wire("token", "shared", "compute", [[117, 79], [672, 79]]), wire("bank", "down", "compute", [[581, 384], [581, 255]]),
    wire("shared", "sum", "compute", [[764, 155], [764, 350]]), wire("down", "sum", "output")],
  experts: {a: expertsA, b: expertsB}, steps: [
    phase("Scores", "Score all routed experts", "Each block has its own router. Its 256 scores depend on the incoming token activation. The colored blocks above let you switch between recurrent and sparse-attention layers.", ["token", "router"], [["token", "router"]], "control", `Block ${layer}: ${kind} → router → expert FFN`),
    phase("Top eight", "Select eight slots for token A", "Eight illustrative IDs light up. The other 248 routed experts do not run for this token. The shared expert is a separate branch and remains available to every token.", ["router", "bank", "shared"], [["router", "bank"], ["token", "shared"]], "compute", `A = {${expertsA.join(", ")}}`),
    phase("Execute", "Run gate, up, and down projections", "The routed dispatch already groups all eight IDs per projection. Gate and up are projected, SiLU gates their product, then down projects to model width. The router weights scale the expert outputs before summation.", ["bank", "down", "sum", "shared"], [["bank", "down"], ["down", "sum"], ["shared", "sum"]], "output", "Σ router_weight[e] × expert[e](x) + gated_shared(x)", ["token", "Expert computation"]),
    phase("Reuse", "Compare token B’s route", "Teal marks the four experts shared by tokens A and B. A batched expert kernel may reuse the packed weights of overlapping experts across token columns. Distinct routes reduce this opportunity.", ["router", "bank", "down"], [["router", "bank"], ["bank", "down"]], "memory", "A ∩ B = {11, 60, 111, 201}", ["moe", "Placement & prefetch"]),
  ]};
}

export function mtp(settings) {
  const accept = settings.accept === "All accepted";
  const expected = ["orbits", "the", "Sun"];
  const draft = accept ? expected : ["orbits", "the", "planet"];
  const nodes = [
    box("s0", 38, 110, 155, 62, "Target pass 1", "Full model → orbits", "compute"),
    box("s1", 223, 110, 155, 62, "Target pass 2", "Full model → the", "compute"),
    box("s2", 408, 110, 155, 62, "Target pass 3", "Full model → Sun", "compute"),
    box("s3", 593, 110, 155, 62, "Commit serially", "One token per pass", "output"),
    box("draft", 38, 288, 155, 64, "MTP draft", "Small proposal path", "control"),
    box("verify", 223, 288, 155, 64, "Target verification", "One multi-position batch", "compute"),
    box("recover", 408, 288, 155, 64, accept ? "Keep all state" : "Rollback suffix", accept ? "Accepted prefix retained" : "Restore valid prefix state", accept ? "output" : "reject"),
    box("emit", 593, 288, 155, 64, "Commit tokens", accept ? "Accepted + bonus token" : "Accepted + correction", "output"),
  ];
  const marks = [frame(24, 53, 740, 149), frame(24, 221, 740, 187),
    text(40, 79, "01 / ORDINARY SEQUENTIAL DECODE", "muted", 11),
    text(40, 247, "02 / DRAFT + TARGET VERIFICATION", "muted", 11)];
  expected.forEach((value, i) => {
    marks.push(cell(53 + 185 * i, 181, 124, 15, value, "output", {showFrom: i + 1}));
    marks.push(cell(48 + 127 * i, 376, 114, 20, draft[i], "control", {showFrom: 1, result: i === 2 && !accept ? "reject" : "output"}));
  });
  marks.push(cell(594, 376, 153, 20, accept ? "orbits the Sun …" : "orbits the Sun", "output", {showFrom: 4}));
  return {
    title: "Target passes vs speculative round", facts: [["Ordinary decode", "1 target token / pass"], ["Proposal example", "3 draft positions"], ["Target verification", "Full vocabulary"], ["Qwen3.5 fixture", "Built-in MTP available"], ["Qwen4 GGUF here", "No MTP tensors"]],
    sources: [["main.cpp: --conversation, --draft-vocab and --draft-lookup"], ["XeSampling.cmake, xe_lm_topk.comp: draft-only proposal scoring"], ["llama.cpp speculative decoding and recurrent rollback; Qwen4 GGUF metadata"]],
    controls: [{key: "accept", label: "Example", values: ["One rejection", "All accepted"]}],
    nodes, marks, links: [wire("s0", "s1", "compute"), wire("s1", "s2", "compute"), wire("s2", "s3", "output"), wire("draft", "verify", "control"), wire("verify", "recover", "compute"), wire("recover", "emit", "output")],
    steps: [
      phase("Prefix", "Start from the same committed prefix", "The upper row generates strictly serially. The lower row illustrates TFactory’s Qwen3.5 built-in MTP route. This Qwen4 GGUF has no MTP tensors; the lower row is not a feature of that checkpoint.", ["s0", "draft"], [], "control"),
      phase("Propose", "Draft plausible candidate tokens", "The MTP head reads target hidden state and proposes a continuation more cheaply than repeated full-model steps. TFactory can restrict proposal vocabulary while leaving target verification full-vocabulary.", ["s0", "s1", "draft", "verify"], [["s0", "s1"], ["draft", "verify"]], "control", `draft: ${draft.join(" ")}`),
      phase("Verify", "Verify candidate positions in one batch", "The target processes the proposed positions under a causal prefix. Multiple columns can share weight tiles. In this greedy example, keep the consecutive matches; probabilistic modes use their configured acceptance rule.", ["s1", "s2", "verify", "recover"], [["s1", "s2"], ["verify", "recover"]], "compute",
        accept ? "✓ orbits   ✓ the   ✓ Sun" : "✓ orbits   ✓ the   ✗ planet → Sun"),
      phase("Reconcile", accept ? "Keep the verified state" : "Discard the rejected suffix", accept ? "All proposal positions were confirmed. Keep the verified state and use the target's next distribution for a possible bonus token." : "Keep the accepted prefix and remove tentative KV and recurrent state for rejected tokens. A recurrent path can restore a snapshot or replay accepted tokens, depending on the configured backend path.", ["s2", "s3", "recover"], [["s2", "s3"]], accept ? "output" : "reject"),
      phase("Commit", "Emit the accepted tokens", "The verified prefix and target correction or bonus are committed. Repeat from the valid state. Net speed depends on acceptance, verification cost, and reuse; this diagram is not a timing comparison.", ["s3", "recover", "emit"], [["recover", "emit"]], "output",
        accept ? "3 accepted + optional target bonus" : "2 accepted + 1 target correction"),
    ],
  };
}

const kernelData = {
  "Fused QKV": {
    baseline: ["Read x for Q", "Read x for K", "Read x for V", "Write Q / K / V"],
    optimized: ["Stage Q8_1 x", "Packed QKV buffer", "Fused projection", "Write Q / K / V"],
    path: "xe_qkv.comp · xe_decode.cpp",
    description: "Matching Q8_0 Q, K and V projections share one staged Q8_1 activation and an eligible packed weight layout. The fused dispatch still produces the original Q, K and V outputs; this is a shape-gated path, not a claim that every Qwen4 projection uses it.",
    formula: "(Q, K, V) = (Wq × x, Wk × x, Wv × x)",
  },
  "SwiGLU": {
    baseline: ["Gate projection", "Up projection", "Read intermediate", "SiLU × up"],
    optimized: ["Stage Q8_1 x", "Packed gate/up", "Fused dot + SiLU", "Write gated result"],
    path: "xe_swiglu.comp · xe_decode.cpp",
    description: "For an eligible dense FFN match, the kernel evaluates the paired gate/up projections, applies SiLU and multiplies within the fused path. The down projection is separate. Qwen4’s routed experts already dispatch grouped expert slots.",
    formula: "SiLU(W_gate × x) ⊙ (W_up × x)",
  },
  "DeltaNet": {
    baseline: ["Convolution", "Activation + update", "Copy new state", "Normalize / gate"],
    optimized: ["Conv + SiLU option", "Gated DeltaNet", "Direct state store", "Gated norm option"],
    path: "xe_gdn.comp · xe_gdn_conv_silu.comp · xe_gdn_store.comp",
    description: "The recurrent path can fuse convolution with SiLU or sink the state copy into the DeltaNet dispatch when the graph matches. Related shape-gated paths handle gated normalization and replay. These are separate eligible fusions; the whole row is not one shader.",
    formula: "state(t−1) → decay + update → state(t), readout(t)",
  },
  "FlashAttention": {
    baseline: ["Write QK scores", "Read for softmax", "Read V and scores", "Write attention"],
    optimized: ["Load K/V tiles", "Online max / sum", "Merge partials", "Write attention"],
    path: "xe_fa_decode*.comp · xe_fa_reduce*.comp · xe_fa_prefill_256.comp",
    description: "Custom FlashAttention computes tiled score/value products while maintaining online softmax statistics. Split decode kernels combine partial outputs using their running max and sum. The conventional row illustrates materialized attention, not a claim that stock Vulkan lacks FlashAttention.",
    formula: "weighted partials → rescale by global max → normalize",
  },
  "LM head": {
    baseline: ["Read quant blocks", "Stock projection", "Write full logits", "Sample"],
    optimized: ["Read Q6_K blocks", "Direct unpack + dot", "Write full logits", "Sample"],
    path: "xe_qwen4.comp · xe_qwen4.cmake · XeSampling.cmake",
    description: "The Qwen4 head specializes the Q6_K 248,320 × 2,048 one-column projection on supported Xe1 UMA. It keeps the full target vocabulary and uses stock Q8_1 activation staging. A separate Qwen3.5 draft-only path can reduce proposal vocabulary; it is not used to truncate this target output.",
    formula: "Q6_K × Q8_1 → scaled accumulators → 248,320 logits",
  },
  "Weight packing": {
    baseline: ["GGUF row blocks", "Original row layout", "Load for one op", "Next projection"],
    optimized: ["Read GGUF rows", "Align / interleave", "Reuse packed buffer", "Fused consumer"],
    path: "xe_pack.hpp · xe_decode.cpp",
    description: "Eligible Q8_0 weights can be copied into a runtime layout with aligned rows or interleaved gate/up blocks. The representation is rearranged, not requantized; the on-disk GGUF is not rewritten. The packed buffer can serve later dispatches.",
    formula: "same quant blocks → different address layout",
  },
  "RSI pruning": {
    baseline: ["Produce activations", "Load all blocks", "All dot products", "Down output"],
    optimized: ["Q8_1 scales", "Local cutoff mask", "Skip inactive work", "Down output"],
    path: "xe_q8.comp · RSI.md · rsi.py",
    description: "RSI applies to eligible Qwen3.5-0.8B Q8_0 runs. A SIMD16 subgroup compares 32-channel blocks with a fraction of the local maximum activation scale. If every token column masks a block, its weights can be skipped; otherwise only inactive column dots are skipped. It is opt-in approximate execution, not exact zero skipping or a Qwen4 path.",
    formula: "threshold 50 → 0.05 × subgroup max scale",
  },
};
export const kernelTabs = Object.keys(kernelData);
export function kernels(settings) {
  const {tab} = settings;
  const model = kernelData[tab];
  const nodes = [];
  const links = [];
  for (const [row, labels] of [model.baseline, model.optimized].entries()) {
    const rowId = row ? "xe" : "ref";
    labels.forEach((label, i) => {
      const tone = i === 0 ? "memory" : i === 3 ? "output" : row ? "compute" : "control";
      nodes.push(box(`${rowId}${i}`, 39 + i * 184, 111 + row * 180, 154, 63, label, "", tone, {small: true, step: i}));
      if (i) links.push(wire(`${rowId}${i - 1}`, `${rowId}${i}`, tone));
    });
  }
  const marks = [frame(24, 56, 731, 139), frame(24, 236, 731, 151),
    text(39, 83, "01 / CONVENTIONAL DATAFLOW", "muted", 11),
    text(39, 264, "02 / TFACTORY SPECIALIZED PATH", "compute", 11),
    text(39, 417, "SCHEMATIC DISPATCH BOUNDARIES · NOT A TIMING TRACE", "muted", 10)];
  if (tab === "RSI pruning") {
    [.8, .02, .5, .03, 1, .01, .1, .035].forEach((value, i) =>
      marks.push(cell(226 + i * 29, 360, 25, 19, value < .05 ? "SKIP" : "DOT", value < .05 ? "disabled" : "compute", {tiny: true, showFrom: 1})));
  }
  return {
    title: `${tab} · execution comparison`, nodes, links, marks,
    facts: [["Backend", "Vulkan on Intel Xe-LP"], ["Comparison", "Illustrative execution"], ["Path", tab], ["Eligibility", "Graph / shape / device guards"]],
    sources: [[model.path], ["XeVulkan.cmake and xe_decode.cmake: injection and guarded dispatch"]],
    steps: model.optimized.map((label, i) => phase(["Inputs", "Stage", "Compute", "Output"][i], label, model.description,
      [`ref${i}`, `xe${i}`, ...(i ? [`ref${i - 1}`, `xe${i - 1}`] : [])],
      i ? [[`ref${i - 1}`, `ref${i}`], [`xe${i - 1}`, `xe${i}`]] : [], i === 0 ? "memory" : i === 3 ? "output" : "compute",
      model.formula, i === 3 && tab === "LM head" ? ["quant", "DP4A"] : null)),
  };
}

export const quantTabs = ["FP32", "FP16", "INT8", "IQ2_XXS", "Q6_K", "DP4A", "GEMV", "GEMM"];
const bits = (x, n) => (x >>> 0).toString(2).slice(-n).padStart(n, "0");
const hex = (x, n) => (x >>> 0).toString(16).toUpperCase().padStart(n, "0");
const signed = (v) => Math.max(-128, Math.min(127, Math.trunc(Number(v) || 0)));
const scalarValues = ["−2.5", "1.5", "0.125", "3.25", "−13"];
const floatBits = new DataView(new ArrayBuffer(4));

function numericFormat(settings) {
  const format = settings.tab;
  const integer = format === "INT8";
  const half = format === "FP16";
  const value = Number(settings.scalar.replace("−", "-"));
  const integerValue = signed(settings.int8);
  floatBits.setFloat32(0, value);
  const word = floatBits.getUint32(0);
  const exp = (word >>> 23 & 255) - 127;
  // All offered floating-point examples are normal and exactly representable in FP16.
  const data = integer ? bits(integerValue, 8) : half ? bits(((word >>> 31) << 15) | ((exp + 15) << 10) | ((word >>> 13) & 1023), 16) : bits(word, 32);
  const gap = data.length === 32 ? 21 : 33;
  const x = (780 - data.length * gap) / 2;
  const expSize = half ? 5 : 8;
  const marks = [text(390, 101, `${format} REGISTER WORD · MSB FIRST`, "muted", 11, "middle")];
  [...data].forEach((bit, i) => marks.push(cell(x + i * gap, 122, gap - 3, 31, bit,
    i === 0 ? "control" : !integer && i <= expSize ? "memory" : "compute",
    {group: i === 0 ? "sign" : !integer && i <= expSize ? "exponent" : "fraction"})));
  marks.push(text(390, 177, integer ? "Signed two's complement" : `1 sign bit   /   ${expSize} exponent bits   /   ${data.length - expSize - 1} fraction bits`, "muted", 11, "middle"));
  const nodes = [
    box("sign", 53, 213, 202, 60, integer ? "High bit" : "Sign", data[0] === "1" ? "Negative" : "Positive", "control"),
    box("exponent", 289, 213, 202, 60, integer ? "Unsigned byte" : "Unbiased exponent", integer ? `${integerValue & 255}` : `${exp}`, "memory"),
    box("fraction", 525, 213, 202, 60, integer ? "Signed value" : "Significand", integer ? `${integerValue}` : `${Math.abs(value / 2 ** exp)}`, "compute"),
    box("out", 289, 340, 202, 58, "Decoded value", `${integer ? integerValue : value}`, "output"),
  ];
  return {title: `${format} bit explorer`, marks, nodes, links: [
    wire("sign", "out", "control", [[154, 369]]), wire("exponent", "out", "memory"), wire("fraction", "out", "compute", [[626, 369]])],
    controls: integer ? [{key: "int8", label: "Signed byte", min: -128, max: 127}] : [{key: "scalar", label: "Example value", values: scalarValues}],
    facts: [["Bit width", `${data.length}`], ["Representation", integer ? "Two’s complement" : "IEEE 754 binary"], ["Example", `${integer ? integerValue : value}`]], sources: [intel, ggml],
    steps: integer ? [
      phase("Read byte", "Read the stored byte", "INT8 holds eight bits. In two's complement the high bit contributes −128, and the other bits contribute their ordinary positive powers of two.", ["sign"], [], "control", data),
      phase("Interpret", "Interpret the bit pattern", "Read the raw unsigned byte, then subtract 256 if the high bit is set. Quantized weights often also carry a scale or offset outside this byte.", ["exponent", "fraction"], [], "compute", `raw ${integerValue & 255} → signed ${integerValue}`),
      phase("Use operand", "Send the byte to an arithmetic lane", "A packed integer dot instruction can consume four such signed bytes from each 32-bit operand.", ["fraction", "out"], [["fraction", "out"]], "output", "", ["quant", "DP4A"]),
    ] : [
      phase("Sign", "Read the sign bit", "A zero sign bit means positive and a one means negative for these examples.", ["sign"], [], "control", data),
      phase("Exponent", "Subtract the exponent bias", "For a normal number the stored exponent is biased. The unbiased exponent determines the power of two.",
        ["exponent"], [], "memory", `e = ${exp + (half ? 15 : 127)} − ${half ? 15 : 127} = ${exp}`),
      phase("Fraction", "Restore the hidden leading one", "For normals, the fraction field encodes the part after the binary point; the leading 1 is implicit. Subnormal, infinity and NaN encodings use different rules.", ["fraction"], [], "compute"),
      phase("Combine", "Reconstruct the floating-point value", "Multiply the sign and normalized significand by two to the unbiased exponent. FP16 saves storage with fewer exponent and fraction bits than FP32.", ["sign", "exponent", "fraction", "out"], [["sign", "out"], ["exponent", "out"], ["fraction", "out"]], "output", `(-1)^${data[0]} × ${Math.abs(value / 2 ** exp)} × 2^${exp} = ${value}`),
    ]};
}

function iq2(settings) {
  const {iqIndex, iqSigns, iqScale} = settings;
  const {grid, mask, scale, values} = decodeIQ2(iqIndex, iqSigns, iqScale);
  const marks = [frame(41, 45, 698, 338), text(55, 67, "IQ2_XXS · ONE 32-WEIGHT SUBBLOCK / FIRST 8-WEIGHT GROUP", "muted", 10),
    text(58, 249, "BYTE ORDER IN THE DECODED CODEBOOK ENTRY", "muted", 10),
    text(58, 325, "SIGNED AND SCALED OUTPUT WEIGHTS", "muted", 10)];
  grid.forEach((value, i) => {
    marks.push(cell(57 + i * 84, 262, 75, 33, hex(value, 2), "memory",
      {group: "lookup", showFrom: 1, reveal: [2, `${hex(value, 2)} · ${mask & 1 << i ? "−" : "+"}`]}));
    marks.push(cell(57 + i * 84, 337, 75, 29, `${values[i]}`, "output", {group: "decoded", showFrom: 3}));
  });
  return {title: "IQ2_XXS codebook decoding", marks,
    controls: [{key: "iqIndex", label: "Grid index", min: 0, max: 255}, {key: "iqSigns", label: "Sign index", min: 0, max: 127}, {key: "iqScale", label: "Scale nibble", min: 0, max: 15}],
    nodes: [
      box("packed", 57, 89, 204, 61, "Packed subblock words", "4 × 8-bit grid indices", "memory"),
      box("lookup", 287, 89, 203, 61, "Codebook lookup", `Index ${iqIndex} · ${bits(iqIndex, 8)}`, "compute"),
      box("mask", 516, 89, 204, 61, "Sign / scale word", `sign ${bits(iqSigns, 7)} · scale ${bits(iqScale, 4)}`, "control"),
      box("decoded", 287, 174, 203, 55, "Scaled lane values", `db = ${scale} · sign mask 0x${hex(mask, 2)}`, "output"),
    ],
    links: [wire("packed", "lookup", "memory"), wire("mask", "decoded", "control", [[618, 202]]), wire("lookup", "decoded", "compute")],
    facts: [["Format", "IQ2_XXS · 2.0625 bits/weight"], ["256-weight block", "FP16 d + 64 payload bytes"], ["Codebook", "256 entries × 8 bytes"], ["Qwen4 distinction", "Q2_K is not IQ2_XXS"]],
    sources: [ggml],
    steps: [
      phase("Read bits", "Read the block and subblock headers", "One 256-weight block stores a half-precision scale d and eight 8-byte subblocks. Each subblock encodes 32 weights: four grid indices in word 0, four 7-bit sign indices and a high 4-bit scale in word 1.", ["packed", "mask"], [], "memory", "word0 = grid[0..3] | word1 = signs[0..3] + scale"),
      phase("Lookup", "Look up eight unsigned magnitudes", "The eight-bit grid index selects eight bytes from ggml’s iq2xxs_grid. These are codebook magnitudes, not eight independent 2-bit integers.", ["packed", "lookup"], [["packed", "lookup"]], "compute", `grid[${iqIndex}] = [${grid.join(", ")}]`),
      phase("Signs", "Expand seven bits to an eight-bit sign mask", "ggml’s ksigns_iq2xs table adds the parity bit to the high position, producing an even-parity mask. Bit j determines whether lane j gets a minus sign.", ["mask", "lookup"], [], "control", `${bits(iqSigns, 7)} → ${bits(mask, 8)}`),
      phase("Scale", "Apply the subblock scale", "The dequantizer multiplies each lookup byte by db and its sign. This example holds the block FP16 scale d at 0.5; the index, mask and scale nibble are editable.", ["lookup", "mask", "decoded"], [["lookup", "decoded"], ["mask", "decoded"]], "output", `db = 0.5 × (0.5 + ${iqScale}) / 4 = ${scale}\ny = [${values.join(", ")}]`),
    ]};
}

export function dot4(a, b, accumulator) {
  return (accumulator + a.reduce((sum, value, i) => sum + value * b[i], 0)) | 0;
}

function q6Block() {
  const low = [3, 14, 5, 1], high = [2, 1, 2, 2], activation = [4, 7, -3, 2];
  const values = low.map((v, i) => (v | high[i] << 4) - 32);
  const dot = dot4(values, activation, 0);
  const marks = [text(46, 39, "Q6_K · ONE 210-BYTE BLOCK", "muted", 11)];
  const fields = [["QL · 128 B", 232], ["QH · 64 B", 185], ["SCALE · 16 B", 142], ["d · 2 B", 117]];
  let fieldX = 46;
  for (const [value, width] of fields) {
    marks.push(cell(fieldX, 56, width, 33, value, "memory", {group: "load"}));
    fieldX += width + 5;
  }
  marks.push(text(46, 130, "FIRST FOUR WEIGHTS OF ONE SIMD LANE’S 16-VALUE GROUP", "muted", 10));
  for (let i = 0; i < 4; i++) {
    const x = 46 + i * 173;
    marks.push(cell(x, 149, 162, 34, `${bits(high[i], 2)} + ${bits(low[i], 4)} → ${bits(values[i] + 32, 6)}`, "memory", {group: "unpack", showFrom: 1}));
    marks.push(cell(x, 201, 162, 33, `q=${values[i]} · x=${activation[i]}`, "compute", {group: "dot", showFrom: 1}));
    marks.push(cell(x, 251, 162, 33, `${values[i]} × ${activation[i]} = ${values[i] * activation[i]}`, "compute", {group: "dot", showFrom: 2}));
  }
  return {title: "Q6_K · direct-unpack output head", marks,
    nodes: [
      box("load", 46, 325, 150, 57, "Load planes", "Little-endian packed data", "memory"),
      box("unpack", 222, 325, 150, 57, "Join + center", "(hi << 4) | lo; then −32", "compute"),
      box("dot", 398, 325, 150, 57, "DP4A", `Example dot = ${dot}`, "compute"),
      box("reduce", 574, 325, 150, 57, "Scale + reduce", "Lane partial → logit", "output"),
    ],
    links: [wire("load", "unpack", "memory"), wire("unpack", "dot"), wire("dot", "reduce", "output")],
    facts: [["Quant block", "256 weights / 210 bytes"], ["Scale group", "16 weights / lane"], ["Activation", "Staged Q8_1"], ["Reduction", "SIMD16 subgroup → one row"]],
    sources: [["xe_qwen4.comp: Q_BITS == 6, dot_block, dot16 and subgroupAdd"], ggml],
    steps: [
      phase("Load", "Read packed planes and scales", "A Q6_K block has separate low-four-bit and high-two-bit planes, sixteen signed scale bytes, and one FP16 scale. The shader reads packed words; odd blocks require a two-byte alignment fixup.", ["load"], [], "memory"),
      phase("Unpack", "Join six bits and subtract the bias", "Each lane handles one 16-value scale group. It extracts two bits from the high plane and four from the low plane, joins them, then subtracts 32 to get signed values. Four of those values are shown.", ["load", "unpack"], [["load", "unpack"]], "compute", "q = ((hi & 3) << 4 | (lo & 15)) − 32"),
      phase("DP4A", "Dot with staged activation bytes", "The shader uses four packed INT8 dot instructions to compute a 16-value partial. The diagram shows one of the four dots and sets the remaining 12 example activation values to zero.", ["unpack", "dot"], [["unpack", "dot"]], "compute", `${dot} = [${values.join(", ")}] · [${activation.join(", ")}]`, ["quant", "DP4A"]),
      phase("Reduce", "Scale the partial and finish the logit", "Apply the weight block scale, signed weight-group scale and Q8_1 activation scale. Lanes accumulate across K blocks, reduce across the SIMD16 subgroup, and lane zero writes the output logit.", ["dot", "reduce"], [["dot", "reduce"]], "output", `example lane partial = 0.125 × (0.25 × −2) × ${dot} = ${dot * -.0625}`, ["kernels", "LM head"]),
    ]};
}
const byteVector = (value) => Array.from({length: 4}, (_, i) => signed(value.split(",")[i]));
const packedHex = (values) => `0x${values.slice().reverse().map(value => hex(value & 255, 2)).join("")}`;

export function arithmetic(settings) {
  const a = byteVector(settings.dpA), b = byteVector(settings.dpB);
  const acc = settings.dpAcc | 0;
  const products = a.map((value, i) => value * b[i]);
  const result = dot4(a, b, acc);
  const marks = [text(390, 36, "ONE ACTIVE SIMD LANE · SIGNED PACKED INT8", "muted", 11, "middle"),
    text(49, 146, "LANE BYTES", "muted", 10), text(49, 196, "BYTE PAIRS", "muted", 10), text(49, 246, "PRODUCTS", "muted", 10)];
  for (let i = 0; i < 4; i++) {
    const x = 164 + i * 140;
    marks.push(cell(x, 125, 125, 37, `A${i}  ${hex(a[i] & 255, 2)}  (${a[i]})`, "memory", {group: "a"}));
    marks.push(cell(x, 175, 125, 37, `B${i}  ${hex(b[i] & 255, 2)}  (${b[i]})`, "memory", {group: "b"}));
    marks.push(cell(x, 225, 125, 37, `${a[i]} × ${b[i]} = ${products[i]}`, "compute", {group: "dot", showFrom: 1}));
  }
  return {
    title: "DP4A · packed integer datapath", marks,
    controls: [{key: "dpA", label: "A (4 bytes)", wide: true}, {key: "dpB", label: "B (4 bytes)", wide: true},
      {key: "dpAcc", label: "INT32 accumulator", min: -2147483648, max: 2147483647}],
    nodes: [
      box("a", 164, 61, 266, 45, "Operand register A", packedHex(a), "memory", {small: true}),
      box("b", 444, 61, 265, 45, "Operand register B", packedHex(b), "memory", {small: true}),
      box("acc", 51, 315, 152, 56, "Accumulator in", `${acc}`, "memory"),
      box("dot", 263, 315, 247, 56, "DP4A reduce + add", `Σ products = ${products.reduce((sum, value) => sum + value, 0)}`, "compute"),
      box("out", 571, 315, 150, 56, "INT32 result", `${result} · 0x${hex(result, 8)}`, "output"),
    ],
    links: [wire("a", "dot", "memory", [[26, 83], [26, 286], [387, 286]]), wire("b", "dot", "memory", [[749, 83], [749, 286], [387, 286]]),
      wire("acc", "dot", "memory"), wire("dot", "out", "output")],
    facts: [["Register operands", "2 × packed 32 bits"], ["Operands per lane", "4 signed bytes × 2"], ["Result", "INT32 + accumulator"], ["Execution", "Vulkan packed integer dot"]],
    sources: [intel, ["xe_qwen4.comp and xe_q8.comp: integer dot and scaling"], ggml],
    steps: [
      phase("Read bytes", "Read two packed registers", "Each 32-bit operand contains four signed 8-bit values. Byte 0 is the least significant byte. Adjust the input fields to see the effect on the final arithmetic.", ["a", "b"], [], "memory", `A = ${packedHex(a)}   B = ${packedHex(b)}`),
      phase("Multiply", "Form four signed products", "Each pair of bytes multiplies independently within the same SIMD lane. The four pair products are combined by packed integer dot hardware.", ["a", "b", "dot"], [["a", "dot"], ["b", "dot"]], "compute", products.join(" + ")),
      phase("Accumulate", "Add the four products to INT32", "The dot result joins the current INT32 accumulator. The example shows ordinary wrapping integer arithmetic; saturation is a separate form.", ["acc", "dot", "out"], [["acc", "dot"], ["dot", "out"]], "output", `${acc} + (${products.join(" + ")}) = ${result}`),
      phase("Scale", "Apply the quantization scales", "DP4A does not apply scales. The shader combines integer partial sums with per-block quantization factors; asymmetric formats may also require offset corrections. Example below uses a symmetric scale for each operand.", ["dot", "out"], [["dot", "out"]], "compute", `example: ${result} × 0.25 × 0.125 = ${result * .03125}`, ["quant", "GEMV"]),
    ],
  };
}

function matrix(settings) {
  const gemm = settings.tab === "GEMM";
  const w = [[1, 2, 0, -1], [2, 0, 1, 1], [-1, 1, 2, 0]];
  const x = [[3, -1, 2, 1], [0, 2, 1, 3], [2, 2, 0, -1]].slice(0, gemm ? 3 : 1);
  const marks = [text(65, 100, "W · 3 ROWS × 4 INPUTS", "memory", 11), text(355, 100, "X · TOKEN COLUMNS", "control", 11),
    text(565, 100, "Y · OUTPUT COLUMNS", "output", 11)];
  w.forEach((row, r) => row.forEach((v, k) => marks.push(cell(65 + k * 43, 124 + r * 39, 37, 33, v, "memory", {k}))));
  x.forEach((col, c) => col.forEach((v, k) => marks.push(cell(355 + c * 43, 124 + k * 39, 37, 33, v, "control", {k}))));
  w.forEach((row, r) => x.forEach((col, c) => marks.push(cell(565 + c * 43, 124 + r * 39, 37, 33, "", "output",
    {partials: row.map((_, k) => row.slice(0, k + 1).reduce((sum, v, i) => sum + v * col[i], 0))}))));
  const nodes = [box("w", 65, 329, 177, 57, "Weight tile", "W[r, k]", "memory"), box("x", 302, 329, 174, 57, "Multiply–accumulate", "acc += W[r,k] × X[k,c]", "compute"),
    box("y", 536, 329, 185, 57, "Output tile", "Y[r, c]", "output")];
  return {title: gemm ? "GEMM · batched token columns" : "GEMV · one token column", nodes, marks,
    links: [wire("w", "x", "memory"), wire("x", "y", "output")],
    facts: [["Workload", gemm ? "Multiple token columns" : "One token column"], ["Example weights", "3 × 4"], ["Example activations", `4 × ${x.length}`], ["Accumulation", "Across the shared K axis"]],
    sources: [ggml, ["xe_qwen4.comp: matrix–vector head; llama.cpp Vulkan matmul backends"]],
    steps: [
      phase("Load", gemm ? "Load a reusable tile" : "Load a vector and weight rows", gemm ? "A weight tile can contribute to multiple output columns. This is the reuse opportunity exploited in prefill or compatible speculative verification batches." : "With one input column, each output gets one dot product. A decode step commonly streams a large fraction of the weights needed for that token.", ["w"], [], "memory"),
      ...w[0].map((_, k) => phase(`k=${k}`, `Accumulate K position ${k}`, gemm ? "Take the highlighted weight column and activation row. Multiply them as an outer product and add into the output tile. Real kernels process multiple K positions at once." : "Multiply this weight column by the highlighted activation. Add a partial sum for each output row.", ["w", "x", "y"], [["w", "x"], ["x", "y"]], "compute", `Y[r,c] += W[r,${k}] × X[${k},c]`)),
      phase("Store", "Store the completed output", "Each cell now contains the sum over all four positions. The diagram uses exact small integers so the partial sums can be checked by hand.", ["x", "y"], [["x", "y"]], "output", "Y = W × X"),
    ]};
}

export function quant(settings) {
  if (settings.tab === "DP4A") return arithmetic(settings);
  if (settings.tab === "IQ2_XXS") return iq2(settings);
  if (settings.tab === "Q6_K") return q6Block();
  if (settings.tab === "GEMV" || settings.tab === "GEMM") return matrix(settings);
  return numericFormat(settings);
}
