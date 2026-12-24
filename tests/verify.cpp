#define MINLM_NO_MAIN
#include "../minlm.cpp"

namespace {

using namespace minlm;

void verify_cpu_projections() {
    CPU cpu(4);
    for (size_t width : {32, 35, 128}) {
        Weight w;
        w.rows = 67;
        w.columns = width;
        Floats input(35 * width);
        for (size_t i = 0; i < input.size(); ++i) input[i] = (int(i % 29) - 14) / 16.f;
        for (int format = 0; format < 3; ++format) {
            for (size_t i = 0; i < width * w.rows; ++i) {
                int v = int(i % 61) - 30;
                if (format == 0) w.fp32.push_back(v / 32.f);
                if (format == 1) w.bf16.push_back(std::bit_cast<uint32_t>(v / 32.f) >> 16);
                if (format == 2) w.int8.push_back(static_cast<int8_t>(v));
            }
            w.scales.assign(w.rows, 1.f / 32);
            for (size_t count = 1; count <= 35; ++count) {
                Floats output(count * w.rows);
                auto batch = std::span(input).first(count * width);
                cpu.linear_batch(w, batch, output);
                if (count == 1) {
                    Floats single(w.rows);
                    cpu.linear(w, std::span(input).first(width), single);
                    check(single == output, "GEMV differs from batch projection");
                }
                for (size_t i = 0; i < output.size(); ++i) {
                    float expected = 0;
                    for (size_t j = 0; j < width; ++j)
                        expected += w.at(i % w.rows * width + j) * input[i / w.rows * width + j];
                    check(output[i] == expected, "CPU projection differs from scalar reference");
                }
                Floats fused(output.size() + 1, -1.f);
                cpu.gate_up_batch(w, w, batch, std::span(fused).first(output.size()));
                check(fused.back() == -1.f, "Padded projection wrote past the batch");
                for (size_t i = 0; i < output.size(); ++i) {
                    float x = output[i], expected = x / (1 + std::exp(-x)) * x;
                    check(std::abs(fused[i] - expected) < 1e-5f, "Fused projection differs from reference");
                }
            }
            w.fp32.clear();
            w.bf16.clear();
        }
    }
}

Tokens ids(const Json& json) {
    Tokens result;
    for (const auto& token : json.array()) result.push_back(static_cast<int>(token.integer()));
    return result;
}

void verify_tokenizer(const Tokenizer& tokenizer, const Config& config, const Json& fixture) {
    for (const auto& example : fixture.at("tokenizer").array()) {
        auto name = example.at("name").string();
        auto tokens = tokenizer.encode(example.at("text").string(), example.at("special").boolean());
        check(tokens == ids(example.at("ids")), "Tokenizer IDs differ for " + name);
        std::string decoded;
        for (int token : tokens) decoded += tokenizer.decode(token);
        check(decoded == example.at("decoded").string(), "Tokenizer decode differs for " + name);
    }
    ChatTemplate chat_template(tokenizer, config);
    if (chat_template.supports_thinking()) {
        std::string prefix = "<|im_start|>assistant\n";
        if (config.architecture != Architecture::qwen3) prefix += "<think>\n";
        check(chat_template.assistant_start(true) == tokenizer.encode(prefix, true), "Thinking prefix differs");
    }
    if (const auto *parser = chat_template.tool_parser()) {
        const auto tools = parser->describe(JsonParser(R"([{"type":"function","function":{"name":"lookup"}}])").parse());
        bool found = false;
        check(parser->visible_prefix("ok<fun", found) == 2 && !found, "Partial tool marker leaked");
        check(parser->visible_prefix("ok<function name=", found) == 2 && found, "Missed tool marker");
        check(parser->visible_prefix("1<2", found) == 3 && !found, "Ordinary text suppressed");
        auto verify = [&](std::optional<std::string> instruction, std::string body) {
            auto expected = tokenizer.encode("<|im_start|>system\n" + body + "<|im_end|>\n", true);
            check(chat_template.tool_system(instruction, tools.description) == expected,
                  "MiniCPM5 tools must share one system message with the instruction");
        };
        BlockManager pool(1, 1, 1);
        Sequence reply(pool, {1}, 1, std::mt19937(42), FinishReason::max_tokens);
        reply.answer = "<think>\n<function name=\"lookup\"></function>";
        check(reply.final_answer().empty(), "Truncated thinking leaked into history");
        reply.answer += "</think>\n\nDone";
        check(reply.final_answer() == "Done" && parser->parse(reply.final_answer(), tools).empty(),
              "Thinking leaked into tool calls");
        auto spec = parser->describe(JsonParser(R"([{"type":"function","function":{"name":"lookup","parameters":{"properties":{"id":{}}}}}])").parse());
        auto calls = parser->parse(R"(<function name="lookup"><param name="id">001</param></function>)", spec);
        check(calls.size() == 1 && calls[0].arguments.at("id").string() == "001", "Tool argument type changed");
        verify(std::nullopt, tools.description);
        verify("Answer briefly.", "Answer briefly.\n\n" + tools.description);
        verify("Before<tool_def_sep>After", "Before" + tools.description + "After");
    }
    const auto& example = fixture.at("forward");
    check(chat_template.prompt(example.at("user").string()) == ids(example.at("prompt_ids")),
          "Chat template differs from the reference");
    if (const auto* history = fixture.find("chat_history")) {
        auto tokens = chat_template.start_tokens();
        auto complete = chat_template.complete_turn(history->at("user").string(), history->at("answer").string());
        auto pending = chat_template.pending_turn(history->at("next_user").string());
        tokens.insert(tokens.end(), complete.begin(), complete.end());
        tokens.insert(tokens.end(), pending.begin(), pending.end());
        check(tokens == ids(history->at("ids")), "Multi-turn chat template differs from the reference");
    }
    std::cout << "Tokenizer and chat template match the reference\n";
}

void verify_logits(Transformer& model, const Config& config, const Json& fixture, bool batched) {
    const auto& example = fixture.at("forward");
    const auto tokens = ids(example.at("prompt_ids"));
    BlockManager pool(config.layers, config.kv_heads * config.head_dim, BlockManager::pages_for(tokens.size()));
    BlockTable sequence(pool);
    std::span<const float> logits;
    for (size_t i = 0; i < tokens.size();) {
        size_t count = batched ? sequence.reserve_tokens(tokens.size() - i) : sequence.try_append_block();
        check(count > 0, "Cannot allocate a page for the reference prompt");
        if (batched)
            logits = model.forward_prefill(sequence, std::span<const int>(tokens).subspan(i, count),
                                          i + count == tokens.size());
        else
            logits = model.forward(sequence, tokens[i], i + count == tokens.size());
        for (size_t step = 0; step < count; ++step) sequence.commit_token(tokens);
        i += count;
    }
    auto best = static_cast<size_t>(std::max_element(logits.begin(), logits.end()) - logits.begin());
    check(best == example.at("argmax").integer(), "First decode token differs from the reference");
    float max_error = 0;
    for (const auto& probe : example.at("logits").array()) {
        size_t token = static_cast<size_t>(probe.at("id").integer());
        float expected = probe.at("value").real();
        check(token < logits.size(), "Reference logit token ID out of range");
        float error = std::abs(logits[token] - expected);
        check(std::isfinite(error) && error <= 0.002f,
              "First-step logit differs at token " + std::to_string(token));
        max_error = std::max(max_error, error);
    }
    std::cout << (batched ? "Batched" : "Single-token")
              << " prefill logits match, max absolute error " << max_error << '\n';
}

std::vector<std::string> generate_prompts(LLMEngine& engine, const ChatTemplate& chat_template,
                                          std::span<const std::string> prompts) {
    std::vector<Tokens> tokenized;
    tokenized.reserve(prompts.size());
    for (const auto& prompt : prompts) tokenized.push_back(chat_template.prompt(prompt));
    return engine.generate(std::move(tokenized), 8, 42);
}

void verify_generation(Transformer& model, const Config& config, const Tokenizer& tokenizer) {
    constexpr size_t context = 64;
    size_t width = config.kv_heads * config.head_dim;
    BlockManager serial_pool(config.layers, width, BlockManager::pages_for(context));
    BlockManager batch_pool(config.layers, width, BlockManager::pages_for(context));
    Sampler sampler(Sampling{0, 20, 0.95f}, tokenizer.known());
    ChatTemplate chat_template(tokenizer, config);
    LLMEngine serial(serial_pool, model, tokenizer, sampler, chat_template.stop_tokens(), context, 1, 16);
    LLMEngine batch(batch_pool, model, tokenizer, sampler, chat_template.stop_tokens(), context, 4, 16);
    std::array<std::string, 4> prompts;
    const std::array questions{"二加二等于多少？", "法国的首都是什么？", "水结冰是什么温度？", "中国的首都是什么？"};
    for (size_t i = 0; i < prompts.size(); ++i)
        prompts[i] = "题目" + std::to_string(i) + "。请不要解释，直接回复问题的答案。你的答复要很简短。" + questions[i];
    if (config.architecture == Architecture::olmoe) {
        const std::array topics{"arithmetic", "geography", "weather", "history"};
        for (size_t i = 0; i < prompts.size(); ++i)
            prompts[i] = "Question " + std::to_string(i) + " about " + topics[i] +
                         ". Please give a concise answer in plain English. Only use a few words. What is your answer?";
    }
    const auto serial_answers = generate_prompts(serial, chat_template, prompts);
    const auto batch_answers = generate_prompts(batch, chat_template, prompts);
    check(serial_answers == batch_answers, "Batch output differs after preemption");
    check(batch.stats().peak_active == 4 && batch.stats().preemptions > 0, "Test did not exercise preemption");
    check(batch.stats().max_prefill_chunk > 1, "Test did not exercise batched prefill");
    std::cout << "Batch output matches serial after " << batch.stats().preemptions << " preemptions\n";

    // Distinct lengths cross page boundaries on different decode steps.
    BlockManager roomy_pool(config.layers, width, 12);
    LLMEngine roomy(roomy_pool, model, tokenizer, sampler, {}, context, 3, 96);
    BlockManager one_pool(config.layers, width, 4);
    LLMEngine one(one_pool, model, tokenizer, sampler, {}, context, 1, 1);
    std::vector<Tokens> staggered{Tokens(17, 100), Tokens(31, 101), Tokens(33, 102)};
    auto expected = one.generate(staggered, 5, 42);
    check(roomy.generate(staggered, 5, 42) == expected, "Cross-page decode batch differs from serial");
    check(roomy.stats().max_prefill_chunk > BlockManager::page_tokens && roomy.stats().decode_batches > 0,
          "Test did not exercise cross-page prefill and multi-request decode");

    std::string prefix = "你是一位中文助手。请仔细阅读以下数学问题。每个问题都独立作答。你的回复必须非常简短，只回答数字。";
    std::array shared{prefix + "二加二等于几？", prefix + "三加五等于几？"};
    if (config.architecture == Architecture::olmoe) {
        prefix = "You are a math tutor. Read the question, answer concisely and use only a number. ";
        shared = {prefix + "What is two plus two?", prefix + "What is three plus five?"};
    }
    size_t reused_before = serial.stats().reused;
    const auto shared_serial_answers = generate_prompts(serial, chat_template, shared);
    const auto shared_batch_answers = generate_prompts(batch, chat_template, shared);
    check(shared_serial_answers == shared_batch_answers, "Shared-prefix batch output differs");
    size_t reused = serial.stats().reused - reused_before;
    check(reused >= BlockManager::page_tokens, "Test did not reuse complete prefix pages");
    std::cout << "Shared prefix reused " << reused << " tokens\n";
}

}

int main(int argc, char** argv) {
    try {
        check(argc == 3, "Usage: minlm-verify MODEL_DIR REFERENCE_JSON");
        verify_cpu_projections();
        auto model_dir = utf8_path(argv[1]);
        auto fixture = read_json(utf8_path(argv[2]));
        Config config(read_json(model_dir / "config.json"));
        Tokenizer tokenizer(model_dir / "tokenizer.json", config);
        verify_tokenizer(tokenizer, config, fixture);
        Transformer model(config, model_dir, 4, 64);
        verify_logits(model, config, fixture, false);
        verify_logits(model, config, fixture, true);
        verify_generation(model, config, tokenizer);
    } catch (const std::exception& error) {
        std::cerr << "minlm-verify: " << error.what() << '\n';
        return 1;
    }
}
