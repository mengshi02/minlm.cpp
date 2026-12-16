#define MINLM_NO_MAIN
#include "../minlm.cpp"
#include <chrono>

namespace {
using namespace minlm;
using Clock = std::chrono::steady_clock;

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
                                            bool need_logits) override {
        auto start = Clock::now();
        auto logits = model_.forward_prefill(state, tokens, need_logits);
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

RgbImage crop_image(const RgbImage &image, const Json &description) {
    const auto &bounds = description.array();
    check(bounds.size() == 4, "Crop requires [left, top, width, height]");
    size_t left = bounds[0].integer(), top = bounds[1].integer();
    size_t width = bounds[2].integer(), height = bounds[3].integer();
    check(left < image.width && top < image.height && width > 0 && height > 0 &&
              width <= image.width - left && height <= image.height - top,
          "Crop lies outside the image");
    RgbImage result{width, height, std::vector<uint8_t>(width * height * 3)};
    for (size_t y = 0; y < height; ++y)
        std::copy_n(image.pixels.data() + ((top + y) * image.width + left) * 3,
                    width * 3, result.pixels.data() + y * width * 3);
    return result;
}

std::string_view trim(std::string_view text) {
    constexpr auto space = " \t\r\n"sv;
    size_t first = text.find_first_not_of(space);
    return first == std::string_view::npos ? std::string_view{} :
           text.substr(first, text.find_last_not_of(space) - first + 1);
}

struct Aggregate {
    size_t exact = 0, total = 0, empty = 0;
    std::vector<double> first_delta;
    void print(std::string_view mode, bool cache, size_t turn) {
        if (!total) return;
        std::sort(first_delta.begin(), first_delta.end());
        std::cout << "{\"event\":\"summary\",\"mode\":" << quote_json(mode)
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
        check(argc >= 3 && argc <= 8,
              "Usage: minlm-vision-bench MODEL_DIR CASES.json [threads] [context] [max-tokens] [max-slices] [on|off|compare]");
        auto directory = utf8_path(argv[1]), manifest = utf8_path(argv[2]);
        size_t threads = argc > 3 ? parse_count(argv[3], 1, 256, "threads") : 8;
        size_t context = argc > 4 ? parse_count(argv[4], 16, 1'000'000, "context") : 2048;
        size_t max_tokens = argc > 5 ? parse_count(argv[5], 1, 1'000'000, "max-tokens") : 32;
        size_t max_slices = argc > 6 ? parse_count(argv[6], 2, 9, "max-slices") : 9;
        std::string_view cache_mode = argc > 7 ? argv[7] : "on";
        check(cache_mode == "on" || cache_mode == "off" || cache_mode == "compare", "Invalid cache mode");
        bool compare = cache_mode == "compare";
        auto root = read_json(directory / "config.json");
        Config config(root);
        check(config.architecture == Architecture::minicpmv && context <= config.context,
              "Benchmark requires MiniCPM-V and a valid context size");
        auto data = read_json(manifest);
        check(!data.array().empty(), "Expected at least one benchmark case");
        HybridTextModel model(config, directory, threads, context);
        model.load_vision_encoder(directory, root);
        ProfiledDecoder decoder(model);
        Tokenizer tokenizer(directory / "tokenizer.json", config.vocab);
        ChatTemplate chat_template(tokenizer, config);
        Sampler sampler(Sampling{0}, tokenizer.known());
        BlockManager pool(config.kv_layers, config.kv_heads * config.head_dim,
                          BlockManager::pages_for(context), false);
        LLMEngine engine(pool, decoder, tokenizer, sampler, chat_template.stop_tokens(), context, 1, 32);
        const std::array modes{"thumbnail"sv, "slices"sv, "crop"sv};
        std::array<std::array<std::vector<Aggregate>, modes.size()>, 2> results;
        size_t compared = 0, mismatches = 0;
        for (const auto &entry : data.array()) {
            const auto &id = entry.at("id").string();
            auto image = RgbImage::load(manifest.parent_path() / utf8_path(entry.at("image").string()));
            const auto &turns = entry.at("turns").array();
            check(!turns.empty(), "Case has no turns: " + id);
            const auto *crop = entry.find("crop");
            for (size_t mode = 0; mode < modes.size(); ++mode) {
                if (mode == 2 && !crop) continue;
                auto input = mode == 2 ? crop_image(image, *crop) : image;
                auto vision_start = Clock::now();
                auto features = model.encode_image(directory, root, std::move(input), mode == 1 ? max_slices : 0);
                double image_ms = milliseconds(Clock::now() - vision_start);
                size_t visual_tokens = 0;
                for (const auto &feature : features->crops) visual_tokens += feature.height * feature.width;
                std::vector<std::pair<std::string, FinishReason>> baseline;
                for (bool cache : {false, true}) {
                    if (!compare && cache != (cache_mode == "on")) continue;
                    Chat chat(chat_template, engine, 42, cache);
                    auto &summaries = results[cache][mode];
                    summaries.resize(std::max(summaries.size(), turns.size()));
                    for (size_t turn = 0; turn < turns.size(); ++turn) {
                        const auto &prompt = turns[turn].at("prompt").string();
                        auto expected = trim(turns[turn].at("expected").string());
                        check(!expected.empty(), "Empty expected answer: " + id);
                        double vision_ms = turn == 0 ? image_ms : 0;
                        auto start = Clock::now();
                        std::optional<double> first;
                        auto stream = [&](std::string_view) {
                            if (!first) first = vision_ms + milliseconds(Clock::now() - start);
                        };
                        decoder.reset();
                        size_t reused_before = engine.stats().session_reused;
                        auto request = turn == 0 ?
                            chat.submit_image(prompt, max_tokens, stream, root, features) :
                            chat.submit_reply(prompt, max_tokens, stream);
                        check(static_cast<bool>(request), "Prompt exceeds benchmark context: " + id);
                        while (!request->done) check(engine.step(), "Generation cannot make progress");
                        double total_ms = vision_ms + milliseconds(Clock::now() - start);
                        bool exact = trim(request->answer) == expected;
                        auto &aggregate = summaries[turn];
                        aggregate.exact += exact;
                        ++aggregate.total;
                        aggregate.empty += !first;
                        if (first) aggregate.first_delta.push_back(*first);
                        std::cout << "{\"event\":\"turn\",\"id\":" << quote_json(id)
                                  << ",\"mode\":" << quote_json(modes[mode])
                                  << ",\"session_cache\":" << (cache ? "true" : "false") << ",\"turn\":" << turn + 1
                                  << ",\"answer\":" << quote_json(request->answer) << ",\"expected\":" << quote_json(expected)
                                  << ",\"exact\":" << (exact ? "true" : "false")
                                  << ",\"finish_reason\":" << quote_json(finish_reason_name(request->reason))
                                  << ",\"encoded_crops\":" << (turn == 0 ? features->crops.size() : 0)
                                  << ",\"encoded_visual_tokens\":" << (turn == 0 ? visual_tokens : 0)
                                  << ",\"session_reused_tokens\":" << engine.stats().session_reused - reused_before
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
        }
        for (bool cache : {false, true})
            for (size_t mode = 0; mode < modes.size(); ++mode)
                for (size_t turn = 0; turn < results[cache][mode].size(); ++turn)
                    results[cache][mode][turn].print(modes[mode], cache, turn + 1);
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
