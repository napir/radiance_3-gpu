/* flint -- Recursive Flint (39.8B-A2.5B): 2 dense + 47 sigmoid MoE layers, sink attention. */
#define FLINT_MODE 1
#define FLINT_NS   flint
#include "flint_hyv3_body.h"
#undef FLINT_MODE
#undef FLINT_NS

#ifndef RAD_ARCH_NO_EXPORTS
RAD_ARCH_PROBE(flint)
static const char* const kFlintTriggers[] = { "<tool_call>" };
static const RadChatFormat kFlintChatFormat = {
    .struct_size = sizeof(RadChatFormat),
    .name = "flint",
    .reasoning_open = "<think>",
    .reasoning_close = "</think>",
    .reasoning_breaks = kFlintTriggers,
    .n_reasoning_breaks = 1,
    .reasoning_in_prompt = RAD_CHAT_THINK_FROM_PROMPT,
    .section_open = nullptr,
    .section_close = nullptr,
    .call_separator = nullptr,
    .call_open = nullptr,
    .call_close = nullptr,
    .name_prefix = "<tool_call>",
    .name_suffix = "",
    .call_end = "</tool_call>",
    .arg_prefix = "<arg_key>",
    .arg_name_suffix = "</arg_key>",
    .arg_value_prefix = "<arg_value>",
    .arg_value_suffix = "</arg_value>",
    .string_value = RAD_CHAT_VALUE_RAW,
    .other_value = RAD_CHAT_VALUE_JSON,
    .value_newlines = 1,
    .triggers = kFlintTriggers,
    .n_triggers = 1,
    .args_form = RAD_CHAT_ARGS_TAGGED,
};
namespace flint {
inline const RadChatFormat* chat_format(const RadModelMeta*) { return &kFlintChatFormat; }
}
RAD_ARCH_CHAT_FORMAT(flint)
RAD_ARCH_MULTI_INSTANCE()
RAD_ARCH_PLUGIN(flint, "flint", "", "0.1.0",
                "Recursive Flint: 2 dense + 47 sigmoid MoE layers, sink attention, 513 window, "
                "a DFlash2 drafter")
#endif
