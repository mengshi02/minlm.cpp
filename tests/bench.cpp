#define MINLM_NO_MAIN
#include "../minlm.cpp"
#include <chrono>

namespace {
using namespace minlm;
using Clock = std::chrono::steady_clock;

void bench(Transformer& model, const Config& config, const Tokenizer& tokenizer,
           size_t prompt_length, size_t lanes) {
    constexpr size_t outputs = 9;
    size_t context = prompt_length + outputs;
    BlockManager pool(config.layers, config.kv_heads * config.head_dim, lanes * BlockManager::pages_for(context));
    Sampler sampler(Sampling{0, 20, 0.95f}, tokenizer.known());
    LLMEngine engine(pool, model, tokenizer, sampler, {}, context, lanes, lanes * 32);
    // Distinct token histories prevent prefix-cache hits. Ignore EOS for fixed work.
    for (size_t lane = 0; lane < lanes; ++lane)
        engine.add_request(Tokens(prompt_length, static_cast<int>(100 + lane)), outputs, std::mt19937(42));
    auto start = Clock::now();
    while (engine.stats().evaluated < lanes * prompt_length) engine.step();
    auto first_tokens = Clock::now();
    while (!engine.is_finished()) engine.step();
    auto end = Clock::now();
    double prefill = std::chrono::duration<double>(first_tokens - start).count();
    double decode = std::chrono::duration<double>(end - first_tokens).count();
    std::cout << "lanes=" << lanes << " prompt_tokens_per_request=" << prompt_length
              << " first_step_ms=" << prefill * 1000 << " prefill_tok_s=" << lanes * prompt_length / prefill
              << " decode_tok_s=" << lanes * (outputs - 1) / decode << '\n';
}
}

int main(int argc, char** argv) {
    try {
        check(argc == 3, "Usage: minlm-bench MODEL_DIR THREADS");
        auto dir = utf8_path(argv[1]);
        Config config(read_json(dir / "config.json"));
        Tokenizer tokenizer(dir / "tokenizer.json", config.vocab);
        Transformer model(config, dir, parse_count(argv[2], 1, 256, "threads"), 265);
        for (size_t length : {32, 256}) {
            bench(model, config, tokenizer, length, 1);
            bench(model, config, tokenizer, length, 4);
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
