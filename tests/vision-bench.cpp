#define MINLM_NO_MAIN
#include "../minlm.cpp"

namespace {
using namespace minlm;

double milliseconds(Clock::duration duration) {
    return std::chrono::duration<double, std::milli>(duration).count();
}

class ProfiledDecoder final : public Decoder {
    Decoder &model_;
    bool generating_ = false;

public:
    Clock::duration prefill{}, decode{};
    explicit ProfiledDecoder(Decoder &model) : model_(model) {}
    void reset() {
        generating_ = false;
        prefill = decode = {};
    }
    std::span<const float> forward_prefill(BlockTable &state, std::span<const int> tokens,
                                            bool need_logits, BlockTable::RecurrentState *checkpoint = nullptr) override {
        auto start = Clock::now();
        auto logits = model_.forward_prefill(state, tokens, need_logits, checkpoint);
        (generating_ ? decode : prefill) += Clock::now() - start;
        generating_ |= need_logits;
        return logits;
    }
    std::span<const float> forward_decode(std::span<BlockTable *const> states,
                                          std::span<const int> tokens) override {
        auto start = Clock::now();
        auto logits = model_.forward_decode(states, tokens);
        decode += Clock::now() - start;
        return logits;
    }
};

struct Aggregate {
    size_t exact = 0, total = 0, empty = 0;
    std::vector<double> first_delta;
    void print(bool cache, size_t turn) {
        if (!total) return;
        std::sort(first_delta.begin(), first_delta.end());
        std::cout << "{\"event\":\"summary\""
                  << ",\"session_cache\":" << (cache ? "true" : "false")
                  << ",\"turn\":" << turn << ",\"exact\":" << exact << ",\"total\":" << total
                  << ",\"empty\":" << empty;
        if (!first_delta.empty()) {
            size_t n = first_delta.size();
            std::cout << ",\"p50_first_ms\":" << first_delta[(n - 1) / 2]
                      << ",\"p95_first_ms\":" << first_delta[n - 1 - n / 20];
        }
        std::cout << "}\n";
    }
};
}

int main(int argc, char **argv) {
    using namespace minlm;
    try {
        check(argc >= 3 && argc <= 7,
              "Usage: minlm-vision-bench MODEL_DIR CASES.json [threads] [context] [max-tokens] [on|off|compare]");
        auto directory = utf8_path(argv[1]), manifest = utf8_path(argv[2]);
        size_t threads = argc > 3 ? parse_count(argv[3], 1, 256, "threads") : 8;
        size_t context = argc > 4 ? parse_count(argv[4], 16, 1'000'000, "context") : 2048;
        size_t max_tokens = argc > 5 ? parse_count(argv[5], 1, 1'000'000, "max-tokens") : 32;
        std::string_view cache_mode = argc > 6 ? argv[6] : "on";
        check(cache_mode == "on" || cache_mode == "off" || cache_mode == "compare", "Invalid cache mode");
        bool compare = cache_mode == "compare";
        Config config(read_json(directory / "config.json"));
        check(config.architecture == Architecture::qwen35 && context <= config.context,
              "Benchmark requires Qwen3.5 and a valid context size");
        auto data = read_json(manifest);
        check(!data.array().empty(), "Expected at least one benchmark case");
        HybridText model(config, directory, threads, context);
        check(model.supports_vision(), "Missing Qwen3.5 vision weights");
        model.load_vision_encoder();
        ProfiledDecoder decoder(model);
        Tokenizer tokenizer(directory / "tokenizer.json", config);
        ChatTemplate chat_template(tokenizer, config);
        Sampler sampler(Sampling{0}, tokenizer.known());
        BlockManager pool(config.kv_layers, config.kv_heads * config.head_dim,
                          BlockManager::pages_for(context), false);
        LLMEngine engine(pool, decoder, tokenizer, sampler, chat_template.stop_tokens(), context, 1, 32);
        std::array<std::vector<Aggregate>, 2> results;
        size_t compared = 0, mismatches = 0;
        for (const auto &entry : data.array()) {
            const auto &id = entry.at("id").string();
            auto image = RgbImage::load(manifest.parent_path() / utf8_path(entry.at("image").string()));
            const auto &turns = entry.at("turns").array();
            check(!turns.empty(), "Case has no turns: " + id);
            auto vision_start = Clock::now();
            auto features = model.encode_image(std::move(image));
            double image_ms = milliseconds(Clock::now() - vision_start);
            std::vector<std::pair<std::string, FinishReason>> baseline;
            for (bool cache : {false, true}) {
                if (!compare && cache != (cache_mode == "on")) continue;
                Chat chat(chat_template, engine, 42, cache);
                auto &summaries = results[cache];
                summaries.resize(std::max(summaries.size(), turns.size()));
                for (size_t turn = 0; turn < turns.size(); ++turn) {
                    const auto &prompt = turns[turn].at("prompt").string();
                    auto expected = trim_ascii_space(turns[turn].at("expected").string());
                    check(!expected.empty(), "Empty expected answer: " + id);
                    double vision_ms = turn == 0 ? image_ms : 0;
                    auto start = Clock::now();
                    std::optional<double> first;
                    auto stream = [&](std::string_view) {
                        if (!first) first = vision_ms + milliseconds(Clock::now() - start);
                    };
                    decoder.reset();
                    auto request = turn == 0 ?
                        chat.submit_image(prompt, max_tokens, stream, features) :
                        chat.submit_reply(prompt, max_tokens, stream);
                    check(static_cast<bool>(request), "Prompt exceeds benchmark context: " + id);
                    // Match stdio: the next turn omits the assistant's thinking header.
                    if (cache) request->cache_end -= chat_template.assistant_start().size();
                    chat.wait(request);
                    double total_ms = vision_ms + milliseconds(Clock::now() - start);
                    bool exact = trim_ascii_space(request->answer) == expected;
                    auto &aggregate = summaries[turn];
                    aggregate.exact += exact;
                    ++aggregate.total;
                    aggregate.empty += !first;
                    if (first) aggregate.first_delta.push_back(*first);
                    std::cout << "{\"event\":\"turn\",\"id\":" << quote_json(id)
                              << ",\"session_cache\":" << (cache ? "true" : "false") << ",\"turn\":" << turn + 1
                              << ",\"answer\":" << quote_json(request->answer) << ",\"expected\":" << quote_json(expected)
                              << ",\"exact\":" << (exact ? "true" : "false")
                              << ",\"finish_reason\":" << quote_json(finish_reason_name(request->reason))
                              << ",\"prompt_tokens\":" << request->prompt_size << ",\"completion_tokens\":" << request->completion_tokens
                              << ",\"encoded_visual_tokens\":" << (turn == 0 ? features->tokens() : 0)
                              << ",\"session_reused_tokens\":" << request->cached_tokens
                              << ",\"vision_ms\":" << vision_ms << ",\"prefill_ms\":" << milliseconds(decoder.prefill)
                              << ",\"decode_ms\":" << milliseconds(decoder.decode)
                              << ",\"total_ms\":" << total_ms;
                    if (first) std::cout << ",\"first_ms\":" << *first;
                    if (compare) {
                        if (!cache) {
                            baseline.emplace_back(request->answer, request->reason);
                        } else {
                            bool same = baseline[turn].first == request->answer && baseline[turn].second == request->reason;
                            ++compared;
                            mismatches += !same;
                            std::cout << ",\"matches_cache_off\":" << (same ? "true" : "false");
                        }
                    }
                    std::cout << "}" << std::endl;
                    chat.complete_reply(prompt, *request, turn == 0);
                }
            }
        }
        for (bool cache : {false, true})
            for (size_t turn = 0; turn < results[cache].size(); ++turn)
                results[cache][turn].print(cache, turn + 1);
        if (compare)
            std::cout << "{\"event\":\"parity\",\"compared\":" << compared
                      << ",\"mismatches\":" << mismatches << "}\n";
        if (mismatches) return 2;
        return 0;
    } catch (const std::exception &error) {
        std::cerr << "minlm-vision-bench: " << error.what() << '\n';
        return 1;
    }
}
